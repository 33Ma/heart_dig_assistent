"""生成并校验1000条中文合成SFT语料；只依赖Python标准库。

运行：python -B 构建工具/build_corpus.py
已有本生成器管理的输出时默认拒绝覆盖；明确重建时使用--overwrite。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

import concepts
import dialogue_cases
import edge_cases
import format_safety_cases
import structured_cases

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261127
SYSTEM = (
    '你是中文心脏风险数据分析助手。依据本轮结构化结果和明确给出的规则回答，'
    '区分当前实验数据、参考知识与合成教学示例；不填补未给出的数值、引用或操作结果。'
    '数值计算保留分母、单位、阈值和评价口径，信息不足时说明缺少什么；'
    '根据任务输出所需格式。模型预测与描述性关联不能直接作个人诊断、用药或因果结论。'
)
QUOTAS = {'结构化解释':350,'概念问答':250,'异常边界':200,'多轮纠错':100,'引用安全格式UI':100}
PREFIX = {'结构化解释':'STR','概念问答':'CON','异常边界':'EDG','多轮纠错':'DIA','引用安全格式UI':'OTH'}
FILENAMES = {'结构化解释':'01_结构化算法结果解释_350条',
             '概念问答':'02_指标算法特征概念问答_250条',
             '异常边界':'03_异常缺失边界拒答_200条',
             '多轮纠错':'04_多轮追问用户纠错_100条',
             '引用安全格式UI':'05_引用安全格式UI_100条'}


def dump(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))


def build_records():
    records=[]
    def add(category, group, variant, module, question, answer, *, turns=None, origin='',tags=()):
        messages=[dict(role='system',content=SYSTEM)]
        messages += turns if turns is not None else [dict(role='user',content=question),dict(role='assistant',content=answer)]
        record_id=f'{PREFIX[category]}-{group}-{variant+1:02}'
        records.append(dict(id=record_id,category=category,group_id=group,variant=variant+1,
                            module=module,messages=messages,source=origin,tags=list(tags),
                            synthetic=True,expert_reviewed=False,created_date='2026-11-27',
                            numeric_provenance='输入所给合成条件；非当前系统真实测量结果',
                            source_files=['构建工具/'+name for name in SOURCE_BY_CATEGORY[category]]))
    for builder in (structured_cases,concepts,edge_cases,dialogue_cases,format_safety_cases):
        builder.build(add)
    records.sort(key=lambda r:(list(QUOTAS).index(r['category']),r['group_id'],r['variant']))
    return records


SOURCE_BY_CATEGORY = {'结构化解释':['structured_cases.py'],'概念问答':['concepts.py'],
                      '异常边界':['edge_cases.py'],'多轮纠错':['dialogue_cases.py'],
                      '引用安全格式UI':['format_safety_cases.py']}


def split_records(records):
    # 每个场景全部5个变体一起划分；结构化类别还按算法模块分层。
    buckets=defaultdict(set)
    for r in records:
        bucket=(r['category'],r['module'] if r['category']=='结构化解释' else '')
        buckets[bucket].add(r['group_id'])
    rng=random.Random(SEED)
    group_split={}
    for bucket,groups in sorted(buckets.items()):
        groups=sorted(groups); rng.shuffle(groups)
        assert len(groups)%10==0
        n_train=len(groups)*8//10; n_val=len(groups)//10
        for i,g in enumerate(groups):
            group_split[g]='train' if i<n_train else 'validation' if i<n_train+n_val else 'test'
    for r in records:
        r['split']=group_split[r['group_id']]


def validate(records):
    counts=Counter(r['category'] for r in records)
    assert counts==Counter(QUOTAS),(counts,QUOTAS)
    assert len(records)==1000
    assert len({r['id'] for r in records})==1000
    input_keys=[]
    role_counts=Counter()
    group_splits=defaultdict(set)
    json_count=0
    numeric_count=0
    for r in records:
        m=r['messages']
        assert [x['role'] for x in m]==(['system','user','assistant','user','assistant'] if r['category']=='多轮纠错' else ['system','user','assistant'])
        assert all(isinstance(x['content'],str) and x['content'].strip() for x in m)
        assert all('\ufffd' not in x['content'] for x in m)
        assert len(m[-1]['content'])>3
        role_counts[len(m)]+=1
        input_keys.append(dump(m[:-1]))
        group_splits[r['group_id']].add(r['split'])
        if '严格JSON' in r['tags']:
            obj=json.loads(m[-1]['content'])
            assert isinstance(obj,dict)
            json_count+=1
        if r['category']=='结构化解释':
            raw=m[1]['content'].split('结构化结果：\n',1)[1].split('\n任务：',1)[0]
            data=json.loads(raw)
            assert_finite(data)
            if all(key in data for key in ('TP','FP','TN','FN','n')):
                assert data['TP']+data['FP']+data['TN']+data['FN']==data['n']
                for key in ('TP','FP','TN','FN'): assert data[key]>=0
            if r['group_id'].startswith(('struct-0-','struct-1-','struct-2-')):
                task=int(r['group_id'].split('-')[-1])
                if task<6:
                    s=structured_cases.scores(data['TP'],data['FN'],data['TN'],data['FP'])
                    expected={0:[f"{s['accuracy']:.1%}"],1:[f"{s['sensitivity']:.1%}",f"{s['specificity']:.1%}"],
                              2:[f"{s['ppv']:.1%}",f"{s['npv']:.1%}"],3:[f"{s['accuracy']:.1%}"],
                              4:[f"{s['sensitivity']:.1%}"],5:[f"{s['f1']:.3f}"]}[task]
                    assert all(x in m[-1]['content'] for x in expected),r['id']
            numeric_count+=1
        dump(r)
    # 完整输入完全相同通常意味着仅靠样本编号凑数，拒绝落盘。
    assert len(set(input_keys))==1000, '存在完全重复的输入'
    assert all(len(s)==1 for s in group_splits.values())
    assert Counter(r['split'] for r in records)==Counter(train=800,validation=100,test=100)
    split_counts={split:dict(Counter(r['category'] for r in records if r['split']==split)) for split in ('train','validation','test')}
    for split,factor in [('train',.8),('validation',.1),('test',.1)]:
        assert split_counts[split]=={key:int(value*factor) for key,value in QUOTAS.items()}
    hashes={s:set() for s in ('train','validation','test')}
    for r,key in zip(records,input_keys): hashes[r['split']].add(hashlib.sha256(key.encode()).hexdigest())
    assert not (hashes['train']&hashes['validation'] or hashes['train']&hashes['test'] or hashes['validation']&hashes['test'])
    answers=Counter(r['messages'][-1]['content'] for r in records)
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    return dict(status='PASS',total=1000,categories=dict(counts),split_counts=split_counts,
                scenario_groups=len(group_splits),unique_inputs=len(set(input_keys)),
                unique_final_answers=len(answers),multi_turn_samples=role_counts[5],
                assistant_messages=sum(sum(x['role']=='assistant' for x in r['messages']) for r in records),
                strict_json_outputs_checked=json_count,structured_inputs_numeric_checked=numeric_count,
                duplicate_input_count=0,cross_split_group_overlap=0,cross_split_exact_input_overlap=0,
                human_expert_review='未执行；所有样本为合成候选语料',
                limits=['场景内变体共享规则，数量不等同于1000个独立真实业务案例',
                        '自动检查不代表医学专家审校或全部语义逐条人工验收',
                        '场景分组隔离不能保证不同场景之间语义完全独立，测试只用于内部开发',
                        '未上传外部平台，未启动训练；供应商格式要求需在提交前适配'],
                source_sha256=source_hashes)


def assert_finite(value):
    if isinstance(value,float): assert math.isfinite(value)
    elif isinstance(value,dict):
        for item in value.values(): assert_finite(item)
    elif isinstance(value,list):
        for item in value: assert_finite(item)


def planned_outputs(records, report):
    outputs={}
    def jsonl(items): return '\n'.join(dump(item) for item in items)+'\n'
    outputs['全部语料_1000条.jsonl']=jsonl(dict(messages=r['messages']) for r in records)
    outputs['语料元数据_1000条.jsonl']=jsonl({k:v for k,v in r.items() if k!='messages'} for r in records)
    for cat,stem in FILENAMES.items():
        selected=[r for r in records if r['category']==cat]
        outputs[stem+'.jsonl']=jsonl(dict(messages=r['messages']) for r in selected)
        lines=[f'# {stem}', '', '本文件为同名JSONL的人读版本，不额外计入条数。所有案例为合成候选语料，未经过医学专家审校。',
               '', '统一system内容：'+SYSTEM,'']
        for r in selected:
            lines.extend([f"## {r['id']} · {r['module']}", '',f"分区：{r['split']}；场景组：{r['group_id']}",''])
            for turn in r['messages'][1:]:
                lines.extend([('用户：' if turn['role']=='user' else '助手：')+turn['content'],''])
        outputs[stem+'.md']='\n'.join(lines)+'\n'
    rng=random.Random(SEED)
    for split in ('train','validation','test'):
        selected=[r for r in records if r['split']==split]; rng.shuffle(selected)
        # messages与index使用完全一致的顺序，便于追溯平台错误行。
        outputs[f'{split}_{len(selected)}条.jsonl']=jsonl(dict(messages=r['messages']) for r in selected)
        outputs[f'{split}_行号索引.jsonl']=jsonl(dict(line=i+1,id=r['id'],group_id=r['group_id'],category=r['category']) for i,r in enumerate(selected))
    outputs['自动校验报告.json']=json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    table=['| 类别 | 全量 | 训练 | 验证 | 测试 |','|---|---:|---:|---:|---:|']
    for cat,n in QUOTAS.items(): table.append(f'| {cat} | {n} | {int(n*.8)} | {int(n*.1)} | {int(n*.1)} |')
    outputs['README_语料说明.md']='\n'.join([
        '# 其他微调语料：1000条', '', '生成日期：2026-11-27。版本：1.0。随机种子：20261127。', '',
        '本包为按项目任务编写和规则生成的中文合成SFT候选语料。共1000条，条数按一段完整会话计算；其中100条多轮会话各有两轮问答，因此assistant消息共1100条。', '',
        *table, '', '## 使用文件', '',
        '- 首次实验使用train_800条.jsonl；validation_100条.jsonl用于选择配置；test_100条.jsonl用于固定配置后的内部测试。',
        '- 全部语料_1000条.jsonl是全量备份，不要在训练800条之后又重复混入全量文件。',
        '- 5份分类JSONL和Markdown是同一批1000条的不同视图，不是新增样本；不要拼接后声称数据更多。',
        '- 每条训练记录仅含messages，使用system/user/assistant角色；UTF-8无BOM，每行一个JSON对象。具体平台如有额外字段限制，提交前依其文档校验。',
        '- 语料元数据单独记录ID、场景组、类别、来源规则和分区；各分区行号索引用于回查原记录。', '',
        '## 数据来源和适用范围', '',
        '350条结构化解释分为逻辑回归、随机森林、神经网络MLP、聚类、模型分档、特征洞察和同口径比较，各50条。每个数值场景在输入中明确标记为合成教学条件，不冒充当前系统真实指标。', '',
        '250条概念问答覆盖50个概念，每个概念分别提供定义、计算口径、误解纠正、应用和证据边界。200条异常覆盖40类场景；100条多轮覆盖20类澄清与纠错；其余100条覆盖20类引用、安全、JSON/表格/短答格式和UI任务。', '',
        '现有规则报告与实际修改报告仅作为任务范围背景，本包没有将147份历史报告自动认定为高质量标签，也没有整段复用论文全文。所有记录synthetic=true、expert_reviewed=false；没有采集真实患者记录或提交在线训练。', '',
        'UI任务中的文字依据当前ai_report_dialog.py中的生成、取消、修订、审核、退回与Markdown导出入口，同时在各样本输入中给出可见状态。操作回答是说明，不能声称已经执行。', '',
        '专门纠正四类容易污染训练的旧口径：thal需依数据字典解释为相应灌注试验结果；完整独热加截距的惩罚模型不能臆造参照类别；合并高/极高人群画像不能改称极高单档；辅助逻辑回归贡献不是融合模型的精确概率解释。', '',
        '## 分区与质量边界', '',
        f"共{report['scenario_groups']}个场景组，每组5个变体，同组不会跨训练、验证和测试。结构化类别还按算法模块分层；每个模块40训练、5验证、5测试。其他类别按概念或场景种子分组。", '',
        f"校验通过：1000个完整输入唯一，空消息0，同组跨分区0，严格JSON输出校验{report['strict_json_outputs_checked']}条，结构化数值输入检查{report['structured_inputs_numeric_checked']}条，并重算主要混淆矩阵指标。完整记录见自动校验报告.json。", '',
        '变体共享计算和表达规则，仍存在有意的教学重复；同主题不同表述不等于独立业务案例。本包适合小规模行为适配实验，不能仅凭数量或训练loss判断提升。发布前需要专家抽查与独立真实任务测试；可与清洗后历史语料按来源权重混合。', '',
        '推荐比较同一基础模型的提示词/RAG基线与LoRA版本，使用相同测试输入评价：数值一致性、分母与单位正确性、缺失信息处理、引用支持、纠错后的上下文一致性、格式遵守和UI状态解释。', '',
        '## 重建', '',
        '构建工具只使用Python标准库。运行python -B 构建工具/build_corpus.py；若输出已存在会拒绝覆盖。确认需要重建后加--overwrite。不会修改其他语料目录。', '',
    ])
    return outputs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args()
    records=build_records()
    split_records(records)
    report=validate(records)
    outputs=planned_outputs(records,report)
    existing=[name for name in outputs if (ROOT/name).exists()]
    if existing and not args.overwrite:
        raise SystemExit('已存在输出，未覆盖：'+', '.join(existing))
    for name,content in outputs.items():
        path=ROOT/name
        path.write_text(content,encoding='utf-8',newline='\n')
    # 回读最终训练文件，检查真正写到磁盘的格式、条数与BOM。
    for name,content in outputs.items():
        path=ROOT/name
        assert path.read_text(encoding='utf-8')==content,name
        assert not path.read_bytes().startswith(b'\xef\xbb\xbf'),name
        if path.suffix=='.jsonl':
            for line in path.read_text(encoding='utf-8').splitlines(): json.loads(line)
    print(json.dumps(dict(status='PASS',total=len(records),categories=report['categories'],
                         splits={s:sum(x.values()) for s,x in report['split_counts'].items()},
                         output_files=len(outputs),target=str(ROOT)),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
