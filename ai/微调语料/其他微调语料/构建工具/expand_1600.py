"""以PE前缀与训练集Few-shot示例组织600条扩充任务，导出1600条版本。

本脚本保存提示设计和本助手离线编写、数值规则完成的标注；不调用在线模型。
旧1000条文件不修改。已有新版本输出时拒绝覆盖。
"""
from __future__ import annotations
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re

import build_corpus as base
from pe_structured_expansion import build_case
from pe_task_expansion import concept_case,edge_case,dialogue_case,other_case

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'PE_FewShots_1600条'
SEED=20261129
QUOTAS={'结构化解释':560,'概念问答':400,'异常边界':320,'多轮纠错':160,'引用安全格式UI':160}
STEMS={'结构化解释':'01_结构化算法结果解释_560条','概念问答':'02_指标算法特征概念问答_400条',
       '异常边界':'03_异常缺失边界拒答_320条','多轮纠错':'04_多轮追问用户纠错_160条',
       '引用安全格式UI':'05_引用安全格式UI_160条'}
PE_COMMON=(
 '你正在为中文心脏风险数据分析Demo扩充SFT标注。根据下方任务规格生成一段独立、可核查的messages会话。'
 '示例只用于学习表达和证据约束，不能复制示例数值、样本编号、结论或引用到新任务。'
 '新任务的显式条件优先；示例中的阈值、数据来源或概率方向不自动适用于新任务。'
 '只使用给定证据；数字必须可复算，遇到信息不足说明缺少什么。'
 '不声称执行未发生的工具、上传或训练，不把关联解释为因果或个体确诊。'
 '返回JSON对象且只有messages键，角色依次为user、assistant；多轮为user、assistant、user、assistant。'
 '最终业务会话不要保留本条扩充指令或下方Few-shot演示。'
)
PE_SPECIAL={
 '结构化解释':'优先组织分母、单位、阈值、验证条件和结果解释；对于反事实推算明确假设，区分实测与期望。',
 '概念问答':'围绕目标概念构造误解纠正、审查卡或演示表达，保持计算口径和边界，避免无条件夸大。',
 '异常边界':'针对当前异常解释哪些能算、哪些不能算、缺哪些条件；不要为了补齐答案编造结果，也不要拒绝正常统计说明。',
 '多轮纠错':'输出两轮完整对话。第一轮依据已知条件，第二轮根据新证据或纠错更新，数值与事实沿用规则须清晰。',
 '引用安全格式UI':'引用限于当前片段且只支持对应论断；严格遵守JSON、表格、句数或可见UI状态要求。',
}


def dump(obj): return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def read_jsonl(path): return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def load_original():
    data=read_jsonl(ROOT/'全部语料_1000条.jsonl')
    metadata=read_jsonl(ROOT/'语料元数据_1000条.jsonl')
    assert len(data)==len(metadata)==1000
    records=[dict(meta,messages=row['messages']) for meta,row in zip(metadata,data)]
    assert Counter(r['category'] for r in records)==Counter(base.QUOTAS)
    assert Counter(r['split'] for r in records)==Counter(train=800,validation=100,test=100)
    assert all(len(v)==5 for v in group(records).values())
    return records


def group(records):
    groups=defaultdict(list)
    for r in records:groups[r['group_id']].append(r)
    return groups


def select_examples(old,record):
    """只选旧train，排除自身源场景；严格JSON任务额外选择格式示例。"""
    candidates=[r for r in old if r['split']=='train' and r['category']==record['category'] and r['group_id']!=record['group_id']]
    assert len(candidates)>=2
    def relevance(r):
        same_module=int(r['module']==record['module'])
        a=set(re.findall(r'[A-Za-z_]+',r['messages'][1]['content'].lower()))
        b=set(re.findall(r'[A-Za-z_]+',record['messages'][1]['content'].lower()))
        return (-same_module,-len(a&b),r['id'])
    candidates.sort(key=relevance)
    first=candidates[0]
    if '严格JSON' in record['tags']:
        formats=[r for r in old if r['split']=='train' and '严格JSON' in r['tags'] and r['id']!=first['id']]
        second=sorted(formats,key=lambda r:r['id'])[record['variant']%len(formats)]
    else:
        # 分别来自两个场景组，不用同一模板的两个数字变体充当两种示例。
        second=next(r for r in candidates if r['group_id']!=first['group_id'])
    return [first,second]


def generation_prompt(record,examples):
    prefix=PE_COMMON+PE_SPECIAL[record['category']]
    messages=[dict(role='system',content=prefix)]
    for i,example in enumerate(examples,1):
        messages.append(dict(role='user',content=f'Few-shot示例{i}，类别：{example["category"]}，模块：{example["module"]}。请按其业务条件标注。\n'+
                        dump([turn for turn in example['messages'][1:] if turn['role']=='user'])))
        messages.append(dict(role='assistant',content=dump(dict(messages=example['messages'][1:]))))
    users=[turn['content'] for turn in record['messages'][1:] if turn['role']=='user']
    target=dict(category=record['category'],module=record['module'],conversation_turns=len(users),user_turns=users,
                response_tags=record['tags'],synthetic=True)
    messages.append(dict(role='user',content='现在完成这一个新任务，不改条件，不复制示例答案：\n'+dump(target)))
    return messages


def expand(old):
    added=[]; prompts=[]
    builders={'概念问答':concept_case,'异常边界':edge_case,'多轮纠错':dialogue_case,'引用安全格式UI':other_case}
    for gid,rows in sorted(group(old).items()):
        source=rows[0]
        for v in range(3):
            if source['category']=='结构化解释':
                q,a,checks=build_case(source['module'],int(gid.split('-')[-1]),v)
                turns=[dict(role='user',content=q),dict(role='assistant',content=a)]
                tags=['合成结果','复合计算或条件核查']
            else:
                turns,tags,checks=builders[source['category']](int(gid.split('-')[-1]),v)
            record=dict(id=f'PE-{gid}-{v+6:02}',category=source['category'],group_id=gid,variant=v+6,
                        module=source['module'],messages=[dict(role='system',content=base.SYSTEM)]+turns,
                        source='PE前缀约束+原train集2-shot示范；本助手离线编写，数值按规则完成',
                        tags=['PE','Few-shot']+tags,synthetic=True,expert_reviewed=False,
                        created_date='2026-11-29',split=source['split'],
                        numeric_provenance='输入合成条件；未调用真实算法实验或在线训练',
                        source_files=['构建工具/expand_1600.py','构建工具/pe_structured_expansion.py' if source['category']=='结构化解释' else '构建工具/pe_task_expansion.py'],
                        checks=checks,parent_group_id=gid,generation_run='offline_authoring',online_model_called=False)
            examples=select_examples(old,record)
            record['few_shot_example_ids']=[r['id'] for r in examples]
            prompts.append(dict(target_id=record['id'],target_split=record['split'],category=record['category'],
                                example_ids=record['few_shot_example_ids'],examples_source_split='train',
                                execution='本助手离线完成，无豆包API请求；此项保存可复用的扩充提示设计',
                                messages=generation_prompt(record,examples)))
            added.append(record)
    assert len(added)==600
    return added,prompts


def calculate(check):
    args=check['args'];name=check['formula']
    if name=='balanced_accuracy':
        tp,fn,tn,fp=args;return (tp/(tp+fn)+tn/(tn+fp))/2
    if name=='ratio':return args[0]/args[1]
    if name=='bayes_ppv':
        se,sp,pr=args;return se*pr/(se*pr+(1-sp)*(1-pr))
    if name=='f2':
        tp,fn,fp=args;return 5*tp/(5*tp+4*fn+fp)
    if name=='scale':return args[0]/args[1]*args[2]
    if name=='linear_cost':return args[0]*args[1]+args[2]*args[3]
    if name=='ece':return sum(abs(x['n']*x['p']-x['events']) for x in args)/sum(x['n'] for x in args)
    if name=='mean':return sum(args)/len(args)
    if name=='exp_difference':return math.exp(args[0]-args[1])
    if name=='sum':return sum(args)
    if name=='squared_norm':return sum(x*x for x in args)
    if name=='weighted_mean':return sum(w*x for w,x in args)/sum(w for w,x in args)
    if name=='logit_mean':
        p=sum(args)/len(args);return math.log(p/(1-p))
    if name=='cohen_d':
        n1,m1,s1,n2,m2,s2=args
        variance=((n1-1)*s1*s1+(n2-1)*s2*s2)/(n1+n2-2)
        return (m1-m2)/math.sqrt(variance)
    if name=='exact_mcnemar':
        b,c=args;return min(1,2*sum(math.comb(b+c,i)*.5**(b+c) for i in range(min(b,c)+1)))
    if name=='net_benefit_difference':
        tp,fp,n,t=args;return tp/n-fp/n*t/(1-t)
    raise AssertionError('未知数值断言：'+name)


def validate(old,new,prompts):
    all_records=old+new
    assert len(all_records)==1600
    assert Counter(r['category'] for r in all_records)==Counter(QUOTAS)
    assert Counter(r['category'] for r in new)==Counter({k:int(v*.6) for k,v in base.QUOTAS.items()})
    assert len({r['id'] for r in all_records})==1600
    groups=group(all_records)
    assert len(groups)==200 and all(len(rows)==8 for rows in groups.values())
    assert all(len({r['split'] for r in rows})==1 for rows in groups.values())
    unique_inputs=set();unique_user_inputs=set();json_count=0;checks_count=0
    for r in all_records:
        messages=r['messages']
        expected=['system','user','assistant','user','assistant'] if r['category']=='多轮纠错' else ['system','user','assistant']
        assert [m['role'] for m in messages]==expected,r['id']
        assert all(isinstance(m['content'],str) and m['content'].strip() and '\ufffd' not in m['content'] for m in messages)
        key=dump(messages[:-1]);userkey=dump([m for m in messages if m['role']=='user'])
        assert key not in unique_inputs,('重复完整输入',r['id'])
        assert userkey not in unique_user_inputs,('重复业务问题',r['id'])
        unique_inputs.add(key);unique_user_inputs.add(userkey)
        if '严格JSON' in r['tags']:
            assert isinstance(json.loads(messages[-1]['content']),dict),r['id']
            json_count+=1
        for check in r.get('checks',[]):
            assert math.isclose(calculate(check),check['value'],rel_tol=1e-10,abs_tol=1e-10),(r['id'],check)
            assert check['display'] in messages[-1]['content'],r['id']
            checks_count+=1
        dump(r)
    split_counts={s:dict(Counter(r['category'] for r in all_records if r['split']==s)) for s in ('train','validation','test')}
    for s,ratio in [('train',.8),('validation',.1),('test',.1)]:
        assert split_counts[s]=={k:int(n*ratio) for k,n in QUOTAS.items()},(s,split_counts[s])
    oldmap={r['id']:r for r in old}
    assert len(prompts)==600
    assert {r['id'] for r in new}=={p['target_id'] for p in prompts}
    for p in prompts:
        assert len(p['example_ids'])==2 and len(set(p['example_ids']))==2
        assert all(oldmap[i]['split']=='train' for i in p['example_ids'])
        assert p['messages'][0]['role']=='system' and 'Few-shot' in dump(p['messages'])
        # 完整目标答案不能被直接塞入生成提示充当输入。
        target=next(r for r in new if r['id']==p['target_id'])
        assert target['messages'][-1]['content'] not in p['messages'][-1]['content']
    return dict(status='PASS',total=1600,original=1000,added=600,categories=QUOTAS,
                added_categories=dict(Counter(r['category'] for r in new)),split_counts=split_counts,
                scenario_groups=200,variants_per_group=8,original_partition_changed=0,
                unique_full_inputs=len(unique_inputs),unique_user_turn_sequences=len(unique_user_inputs),
                unique_final_answers=len({r['messages'][-1]['content'] for r in all_records}),
                cross_split_group_overlap=0,multi_turn_samples=160,assistant_messages=1760,
                strict_json_outputs_checked=json_count,new_numeric_assertions_recomputed=checks_count,
                pe_expansion_tasks=600,few_shot_examples_per_task=2,examples_from_old_train_only=True,
                online_doubao_generation=False,expert_reviewed=False,
                method='前缀+2-shot提示设计；本助手离线编写新任务与标注、规则计算数值；未调用豆包API',
                limits=['1000到1600增加的是变体和任务覆盖，独立场景组仍为200个',
                        '不是在线豆包批量生成的原始响应，PE提示可导出复用',
                        '自动检查不等于医学专家审校、全部语义准确或泛化提升',
                        '测试保持原场景分区，用于内部开发，仍需独立真实任务评价'])


def jsonl(rows):return '\n'.join(dump(x) for x in rows)+'\n'


def outputs(old,new,prompts,report):
    all_records=old+new; out={}
    out['全部语料_1600条.jsonl']=jsonl(dict(messages=r['messages']) for r in all_records)
    out['新增语料_600条.jsonl']=jsonl(dict(messages=r['messages']) for r in new)
    out['语料元数据_1600条.jsonl']=jsonl({k:v for k,v in r.items() if k!='messages'} for r in all_records)
    out['PE_FewShots_扩充提示_600任务.jsonl']=jsonl(prompts)
    for category,stem in STEMS.items():
        records=[r for r in all_records if r['category']==category]
        out[stem+'.jsonl']=jsonl(dict(messages=r['messages']) for r in records)
        lines=[f'# {stem}','','同名JSONL的人读视图，同一记录不重复计数。PE扩充标记对应本轮新增600条。','']
        for r in records:
            lines.extend([f'## {r["id"]} · {r["module"]}',f'分区：{r["split"]}；场景：{r["group_id"]}；变体：{r["variant"]}。',''])
            for m in r['messages'][1:]:lines.extend([('用户：' if m['role']=='user' else '助手：')+m['content'],''])
        out[stem+'.md']='\n'.join(lines)+'\n'
    rng=random.Random(SEED)
    for split in ('train','validation','test'):
        records=[r for r in all_records if r['split']==split];rng.shuffle(records)
        out[f'{split}_{len(records)}条.jsonl']=jsonl(dict(messages=r['messages']) for r in records)
        out[f'{split}_行号索引.jsonl']=jsonl(dict(line=i+1,id=r['id'],category=r['category'],group_id=r['group_id']) for i,r in enumerate(records))
    out['自动校验报告_1600条.json']=json.dumps(report,ensure_ascii=False,indent=2)+'\n'
    table=['| 类别 | 原有 | 新增 | 总计 | 训练 | 验证 | 测试 |','|---|---:|---:|---:|---:|---:|---:|']
    for cat,total in QUOTAS.items():
        table.append(f'| {cat} | {base.QUOTAS[cat]} | {total-base.QUOTAS[cat]} | {total} | {int(total*.8)} | {int(total*.1)} | {int(total*.1)} |')
    out['README_1600条使用说明.md']='\n'.join([
      '# PE + Few-shot扩充至1600条','','生成日期：2026-11-29。版本2.0。','',*table,'',
      '## 首次使用','',
      '使用train_1280条.jsonl训练，validation_160条.jsonl选择配置，test_160条.jsonl固定配置后评价。全量、分区、分类与Markdown都是同一1600条的不同视图，不要拼接重复训练。', '',
      '新增语料_600条.jsonl仅含本轮增量，原有1000条的messages逐条保持不变。每条训练对象只有messages，角色格式与原版相同。160条多轮会话各含2轮问答，总assistant消息1760条。', '',
      '## PE与Few-shot如何应用','',
      '前缀定义任务角色、证据优先级、数值规则、输出结构及分类专项要求。每个新任务再选2条原train记录作完整示范；严格JSON任务配备格式示例，所有示例均可按ID追溯。', '',
      'PE_FewShots_扩充提示_600任务.jsonl保存600份具体生成提示，每份含前缀、2-shot输入输出和待完成的新任务。PE_FewShots_提示模板与示例.md提供五类模板及代表例子。', '',
      '本轮样本与标注由本助手按上述前缀和示例约束离线编写，数值再由规则完成和复核；没有调用在线豆包或提交训练任务。提示文件是可复用的扩充任务设计，不是伪称存在的API请求日志。', '',
      '最终SFT文件只保留独立业务条件和标准回答，去掉用于数据合成的PE要求与示范，避免让模型学习复述扩充流程。多轮任务保留业务追问与纠正。', '',
      '## 覆盖与分区','',
      '沿用原200个场景组，每组由5条扩成8条：结构化每模块80条；概念50组各8条；异常40组各8条；多轮与引用/格式/UI各20组各8条。所有新增条目继承源场景的分区，原train/validation/test归属不变。', '',
      '新增结构化任务涉及平衡准确率、F2、错误代价、贝叶斯教学推算、ECE、类别对比、成员稳定性、原始概率边界和配对比较。新增其他任务涉及复合异常、信息纠正、临时引用编号、严格JSON和审核状态。', '',
      '数量增加不等于独立场景从200增至1600。生成提示只使用原训练示例，测试样本及其答案没有用于Few-shot示范；跨场景仍可能共享基础概念，因此仅作为内部开发评价。', '',
      f'自动校验：总数1600、完整业务输入1600个唯一、跨分区场景重叠0、严格JSON {report["strict_json_outputs_checked"]}条、新增数值断言复算{report["new_numeric_assertions_recomputed"]}项。详细结果与来源SHA256见自动校验报告。', '',
      '所有新增条目为合成候选语料、expert_reviewed=false；未做医学专家逐条审校，训练效果需实测。旧1000条的已知质量边界继续适用。', '',
      '## 重建','',
      '从上级目录的原1000条读取，运行python -B 构建工具/expand_1600.py。输出目录存在任何同名产物时拒绝覆盖，不修改原1000条。', '',
    ])
    template=['# PE前缀、2-shot与具体任务示例','','以下提示用于合成标注，不是追加到最终SFT样本中的业务上下文。','',
              '## 统一前缀','',PE_COMMON,'']
    oldmap={r['id']:r for r in old}
    for cat in QUOTAS:
        p=next(x for x in prompts if x['category']==cat)
        template.extend(['## '+cat,'',PE_SPECIAL[cat],'',f'任务ID：{p["target_id"]}。示例均来自原train：'+', '.join(p['example_ids'])+'。',''])
        for i,rid in enumerate(p['example_ids'],1):
            r=oldmap[rid];template.extend([f'### 示例{i}：{rid}',''])
            for m in r['messages'][1:]:template.extend([('输入：' if m['role']=='user' else '输出：')+m['content'],''])
        template.extend(['### 待扩充任务','',p['messages'][-1]['content'],''])
    out['PE_FewShots_提示模板与示例.md']='\n'.join(template)+'\n'
    return out


def main():
    originals=[p for p in ROOT.iterdir() if p.is_file()]
    before={str(p):sha(p) for p in originals}
    old=load_original();new,prompts=expand(old)
    report=validate(old,new,prompts)
    report['original_file_sha256']=before
    report['builder_sha256']={p.name:sha(p) for p in Path(__file__).parent.glob('pe_*.py')}
    report['builder_sha256'][Path(__file__).name]=sha(Path(__file__))
    content=outputs(old,new,prompts,report)
    existing=[name for name in content if (OUT/name).exists()]
    if existing:raise SystemExit('拒绝覆盖已有1600条版本：'+', '.join(existing))
    OUT.mkdir(exist_ok=True)
    for name,value in content.items():
        (OUT/name).write_text(value,encoding='utf-8',newline='\n')
    assert all(sha(Path(p))==digest for p,digest in before.items()),'旧版文件发生变化'
    for name,value in content.items():
        path=OUT/name
        assert path.read_text(encoding='utf-8')==value
        assert not path.read_bytes().startswith(b'\xef\xbb\xbf')
        if name.endswith('.jsonl'):
            actual=read_jsonl(path)
            assert len(actual)==len(value.splitlines())
    print(json.dumps(dict(status=report['status'],total=1600,added=600,categories=QUOTAS,
                         splits={s:sum(x.values()) for s,x in report['split_counts'].items()},
                         new_numeric_checks=report['new_numeric_assertions_recomputed'],
                         outputs=len(content),path=str(OUT)),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
