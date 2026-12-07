"""统一微调语料数量口径；只读取原始语料，输出统计与完全重复清单。"""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parent.parent
LATEST=ROOT/'其他微调语料'/'PE_FewShots_1600条'
DATE='2026-11-29'


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def relative(path):return path.relative_to(ROOT).as_posix()


def main():
    latest_path=LATEST/'全部语料_1600条.jsonl'
    rows=read_jsonl(latest_path)
    meta=read_jsonl(LATEST/'语料元数据_1600条.jsonl')
    assert len(rows)==len(meta)==1600
    ids={m['id']:r for m,r in zip(meta,rows)}
    unique_rows={canonical(r) for r in rows}
    user_inputs={canonical([m for m in r['messages'] if m['role']=='user']) for r in rows}
    assert len(unique_rows)==len(user_inputs)==1600
    old=read_jsonl(ROOT/'其他微调语料'/'全部语料_1000条.jsonl')
    increment=read_jsonl(LATEST/'新增语料_600条.jsonl')
    assert len(old)==1000 and len(increment)==600
    assert rows[:1000]==old and rows[1000:]==increment
    groups=defaultdict(set)
    for m in meta:groups[m['group_id']].add(m['split'])
    assert len(groups)==200 and all(len(s)==1 for s in groups.values())
    splits={}
    for s,n in [('train',1280),('validation',160),('test',160)]:
        part=read_jsonl(LATEST/f'{s}_{n}条.jsonl')
        index=read_jsonl(LATEST/f'{s}_行号索引.jsonl')
        assert len(part)==len(index)==n
        assert all(row==ids[item['id']] for row,item in zip(part,index))
        splits[s]=n
    rule_files=[];rule_pairs=[]
    pattern=re.compile(r'^## (\d{2})\. 问题：(.*?)\n\s*\n结果：(.*?)(?=\n## \d{2}\. 问题：|\Z)',re.M|re.S)
    for path in sorted((ROOT/'规则生成报告').glob('*30问30答.md')):
        text=path.read_text(encoding='utf-8-sig').replace('\r\n','\n')
        pairs=[dict(number=int(num),question=q.strip(),answer=a.strip()) for num,q,a in pattern.findall(text)]
        assert [x['number'] for x in pairs]==list(range(1,31)),path
        rule_files.append(dict(path=relative(path),pairs=len(pairs),sha256=sha(path)))
        rule_pairs.extend(pairs)
    assert len(rule_pairs)==180
    unique_rule_pairs={canonical(dict(question=p['question'],answer=p['answer'])) for p in rule_pairs}
    assert len(unique_rule_pairs)==180
    # 完全一致的单轮问答比较；不把语义相近误称为完全去重。
    latest_single_pairs=set()
    for row in rows:
        if len(row['messages'])==3:
            latest_single_pairs.add(canonical(dict(question=row['messages'][1]['content'].strip(),answer=row['messages'][2]['content'].strip())))
    cross_overlap=unique_rule_pairs & latest_single_pairs
    actual_files=sorted((ROOT/'实际修改报告').rglob('*.md'))
    hash_groups=defaultdict(list)
    for path in actual_files:hash_groups[sha(path)].append(path)
    duplicate_groups=[dict(sha256=h,keep_candidate=relative(paths[0]),
                           other_copies=[relative(p) for p in paths[1:]],file_count=len(paths))
                      for h,paths in sorted(hash_groups.items()) if len(paths)>1]
    actual_unique=len(hash_groups)
    dirs=Counter(relative(p.parent) for p in actual_files)
    multiturn=sum(len(r['messages'])==5 for r in rows)
    assistant_messages=sum(sum(m['role']=='assistant' for m in r['messages']) for r in rows)
    paired_total=len(rows)+len(unique_rule_pairs)-len(cross_overlap)
    # 素材项混合会话/问答/文档三种单位，特意保留mixed标识。
    mixed_total=paired_total+actual_unique
    corpus=dict(
        counted_on=DATE,status='PASS',scope=str(ROOT),
        recommended_wording=f'当前已结构化会话1600条；另有规则问答180组；实际报告147份、文件完全去重后140份。',
        directly_formatted_conversations=len(rows),
        paired_candidates_including_rule_qa=paired_total,
        report_files_raw=len(actual_files),report_files_unique_sha256=actual_unique,
        report_exact_duplicate_copies=len(actual_files)-actual_unique,
        mixed_material_items_before_report_dedup=len(rows)+len(rule_pairs)+len(actual_files),
        mixed_material_items_after_exact_report_dedup=mixed_total,
        mixed_material_items_unit='会话条+问答组+报告份的素材汇总，不是已完成训练样本数',
        semantic_dedup_performed=False,
        current_conversation_package=dict(path=relative(latest_path),count=1600,categories=dict(Counter(m['category'] for m in meta)),
            splits=splits,multiturn_conversations=multiturn,assistant_messages=assistant_messages,
            scenario_groups=len(groups),variants_per_group=8,unique_user_inputs=len(user_inputs),
            synthetic=True,expert_reviewed=False),
        rule_qa=dict(count=len(rule_pairs),unique_exact_pairs=len(unique_rule_pairs),
                     exact_overlap_with_single_turn_current_package=len(cross_overlap),
                     status='Markdown已配对，尚未纳入1600条JSONL及其分区；数值与旧口径需审查',files=rule_files),
        actual_reports=dict(raw=len(actual_files),unique_sha256=actual_unique,
            duplicate_copies=len(actual_files)-actual_unique,duplicate_groups=len(duplicate_groups),
            status='文档素材；尚未统一恢复输入上下文、标注与分区，不自动按文件数当作训练会话',
            directories=dict(dirs)),
        excluded_from_additional_sample_count=[
            dict(item='原1000条',reason='完整包含于最新1600条，属于历史版本'),
            dict(item='新增600条',reason='是1600条中后600条，不额外累加'),
            dict(item='5份分类JSONL、Markdown和全量/分区副本',reason='同一批样本的不同视图'),
            dict(item='600份PE/Few-shot扩充提示',reason='生成任务设计，非新增标注会话'),
            dict(item='元数据、行号索引、README、统计、构建脚本',reason='辅助文件'),
        ],
        source_sha256=dict(latest=sha(latest_path),original1000=sha(ROOT/'其他微调语料'/'全部语料_1000条.jsonl'),increment600=sha(LATEST/'新增语料_600条.jsonl')),
    )
    assert multiturn==160 and assistant_messages==1760
    table=['| 来源 | 文件或原始数量 | 统一计数 | 当前状态 |','|---|---:|---:|---|',
           f'| 其他微调语料最新版本 | 1600条 | 1600条会话 | JSONL已分区 |',
           f'| 规则生成报告 | 6份正文文件 | {len(rule_pairs)}组问答 | Markdown已配对，待审核转换 |',
           f'| 实际修改报告 | {len(actual_files)}份 | {actual_unique}份不同文件 | SHA256完全去重计数，尚未转换会话 |']
    text='\n'.join([
      '# 微调语料数量统一口径','',f'统计日期：{DATE}。范围：当前“微调语料”目录。','',
      '**统一对外表述：已有1600条结构化微调会话；另有180组规则问答，以及147份实际修改报告（文件完全去重后140份）。**','',
      *table,'',
      '## 怎么报总数','',
      f'- 已按对话JSONL组织：**{len(rows)}条**，这里表示格式准备完成，不等于已上传、已训练或经专家审校。',
      f'- 已有输入输出配对候选：**{paired_total}组/段** = 1600条会话 + 180组规则问答；这180组尚未加入最新分区。',
      f'- 全部素材项：原始合计{len(rows)+len(rule_pairs)+len(actual_files)}项，报告文件完全去重后**{mixed_total}项** = 1600条会话 + 180组问答 + 140份报告。会话和文档单位不同，**不能写成{mixed_total}条已就绪训练样本**。',
      '- 当前没有执行全库语义去重；内容相近、旧算法版本和不同表达的报告，仍需质量审查。','',
      '## 最新1600条的配比与分区','',
      '| 类别 | 数量 | 比例 |','|---|---:|---:|',
      *[f'| {cat} | {count} | {count/1600:.0%} |' for cat,count in corpus['current_conversation_package']['categories'].items()], '',
      '训练1280条，验证160条，测试160条；合计1600。160条多轮会话各含两轮问答，因此共1760条assistant消息，不能把消息数当作会话数。共200个场景组、每组8个变体。','',
      '35%/25%/20%/10%/10%只适用于这1600条包；若纳入规则问答或实际报告，需要重新分类、去重、划分和计算比例。','',
      '## 不能重复相加的文件','',
      '旧1000条和新增600条已经完整包含在1600条中。分类文件、Markdown、train/validation/test、元数据及索引都属于同一批样本的不同视图。600份PE/Few-shot提示是扩充任务，不是额外600条SFT样本。','',
      '## 实际报告完全重复情况','',
      f'共{len(duplicate_groups)}组完全重复，额外副本{len(actual_files)-actual_unique}份。仅统计、不删除或移动文件。具体路径与SHA256见“实际修改报告_完全重复清单.json”。','',
      '| 子目录 | 报告文件数 |','|---|---:|',
      *[f'| {directory} | {count} |' for directory,count in sorted(dirs.items())], '',
      '## 应使用的文件','',
      '[训练集1280条](其他微调语料/PE_FewShots_1600条/train_1280条.jsonl)、[验证集160条](其他微调语料/PE_FewShots_1600条/validation_160条.jsonl)、[测试集160条](其他微调语料/PE_FewShots_1600条/test_160条.jsonl)。','',
      '原始文件保留不变。统计脚本位于“统计工具/统计微调语料.py”，可重新运行更新清单。','',
    ])
    outputs={'微调语料数量统一说明.md':text,
             '微调语料数量统计.json':json.dumps(corpus,ensure_ascii=False,indent=2)+'\n',
             '实际修改报告_完全重复清单.json':json.dumps(dict(raw_files=len(actual_files),unique_files=actual_unique,duplicate_groups=duplicate_groups,
                method='原始文件字节SHA256，未删除或移动，仅列出候选副本'),ensure_ascii=False,indent=2)+'\n'}
    for name,value in outputs.items():
        path=ROOT/name
        path.write_text(value,encoding='utf-8',newline='\n')
        assert path.read_text(encoding='utf-8')==value
    print(json.dumps({key:corpus[key] for key in ['status','directly_formatted_conversations','paired_candidates_including_rule_qa',
         'report_files_raw','report_files_unique_sha256','report_exact_duplicate_copies','mixed_material_items_after_exact_report_dedup']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
