"""350条有完整数值上下文的合成解释任务；不声称为真实实验。"""

import json
import math


def pack(module, payload, question):
    return f'以下为合成教学场景，不代表系统当前真实测量值。\n模块：{module}\n结构化结果：\n{json.dumps(payload, ensure_ascii=False)}\n任务：{question}'


def scores(tp, fn, tn, fp):
    n = tp + fn + tn + fp
    return dict(n=n, sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
                accuracy=(tp+tn)/n, ppv=tp/(tp+fp), npv=tn/(tn+fn),
                f1=2*tp/(2*tp+fp+fn))


def build(add):
    for mi, module in enumerate(('逻辑回归', '随机森林', '神经网络MLP')):
        for task in range(10):
            for v in range(5):
                tp, fn, tn, fp = 63+mi*5+v*3, 17+v, 88+v*2, 12+mi+v
                s = scores(tp, fn, tn, fp)
                auc = round(0.79+mi*.018+v*.021, 3)
                context = dict(evaluation='分层5折OOF', threshold=0.5, positive_definition='target>0',
                               TP=tp, FN=fn, TN=tn, FP=fp, n=s['n'])
                if task == 0:
                    q = '用计数解释模型的总体正确率与错误类型。'
                    a = f"共{s['n']}例，正确{tp+tn}例，准确率{s['accuracy']:.1%}；漏检{fn}例、误报{fp}例。该准确率只对应阈值0.5和本次OOF评价，不能由它推断概率校准质量。"
                elif task == 1:
                    q = '请分别解释敏感度与特异度，并说明分母。'
                    a = f"实际阳性{tp+fn}例中检出{tp}例，敏感度{s['sensitivity']:.1%}；实际阴性{tn+fp}例中正确排除{tn}例，特异度{s['specificity']:.1%}。二者回答的对象不同。"
                elif task == 2:
                    q = '预测阳性和预测阴性分别有多可信？'
                    a = f"预测阳性{tp+fp}例中实际阳性{tp}例，PPV为{s['ppv']:.1%}；预测阴性{tn+fn}例中实际阴性{tn}例，NPV为{s['npv']:.1%}。这是当前样本中的经验比例，换人群后需要重新评价。"
                elif task == 3:
                    context['roc_auc'] = auc
                    q = '能否把AUC直接说成准确率？请用本次数据解释。'
                    a = f"本次ROC-AUC为{auc:.3f}，反映排序能力；准确率由阈值0.5下四格计数计算，为{s['accuracy']:.1%}。两者不是同一指标，不应把AUC写成分类正确比例。"
                elif task == 4:
                    context['positive_threshold_0_3'] = dict(TP=tp+6, FN=fn-6, TN=tn-9, FP=fp+9)
                    q = '从0.5降低到0.3后，漏检与误报怎样变化？'
                    a = f"漏检从{fn}降至{fn-6}例，减少6例；误报从{fp}增至{fp+9}例，增加9例。敏感度由{s['sensitivity']:.1%}升至{(tp+6)/(tp+fn):.1%}，特异度由{s['specificity']:.1%}降至{(tn-9)/(tn+fp):.1%}。选择阈值要明确这两类错误的代价。"
                elif task == 5:
                    q = '给出F1计算结果，并解释它没有覆盖的信息。'
                    a = f"F1=2×{tp}/(2×{tp}+{fp}+{fn})={s['f1']:.3f}。它综合阳性精确率和召回率，没有直接使用真阴性，也不能评价概率校准。"
                elif task == 6:
                    before, after = round(.16-v*.009+mi*.002,3), round(.145-v*.007+mi*.002,3)
                    context = dict(evaluation='独立留出评价，校准器只在训练数据拟合',
                                   roc_auc_before=auc, roc_auc_after=auc,
                                   brier_before=before, brier_after=after)
                    q = '校准后模型是否改善？只根据给定信息判断。'
                    a = f"Brier从{before:.3f}降至{after:.3f}，下降{before-after:.3f}，说明这份评价数据上的概率平方误差改善；AUC保持{auc:.3f}，排序能力未变。没有区间和独立重复结果，不能断言改善在其他人群也成立。"
                elif task == 7:
                    vals = [round(auc+d,3) for d in (-.055,-.018,.012,.028,.033)]
                    context = dict(fold_roc_auc=vals, folds=5, split='分层交叉验证')
                    mean = sum(vals)/5
                    q = '概括折间表现，可以称它稳定吗？'
                    a = f"5折AUC范围{min(vals):.3f}至{max(vals):.3f}，算术均值{mean:.3f}。折间有波动；5个折分数不应被当成5个独立实验来证明稳定，建议补充重复划分或外部验证。"
                elif task == 8:
                    if mi == 0:
                        beta = (-.45,-.2,.15,.4,.7)[v]
                        context = dict(feature='oldpeak', coefficient=beta, unit='数据字典定义的1单位',
                                       specification='模拟无惩罚、正确设定的逻辑回归；其他协变量保持不变', p_value=None)
                        q = '将系数转换为OR并说明方向。'
                        a = f"OR=exp({beta:.2f})={math.exp(beta):.3f}。其他协变量不变时，oldpeak每增加1个数据字典单位，阳性优势{'升高' if beta>0 else '降低'}。这是模型条件关联，不能把OR当作概率倍数；未提供p值或区间，不能判断显著性。"
                    elif mi == 1:
                        trees, leaf = (100,200,300,400,600)[v], (1,2,3,5,8)[v]
                        context = dict(n_estimators=trees, min_samples_leaf=leaf, max_features='sqrt', performance=None)
                        q = '只根据参数能否判断表现？解释两个参数作用。'
                        a = f"{trees}棵树表示集成规模，叶节点至少{leaf}个样本限制树的局部复杂度。参数能说明配置，不能推导AUC或临床效果；需用固定划分比较实际折外指标。"
                    else:
                        layers = [(8,),(16,),(16,8),(32,16),(48,24)][v]
                        context = dict(hidden_layers=layers, activation='relu', optimizer='adam', max_iter=800,
                                       actual_iter=125+v*46, early_stopping=True)
                        q = '解释网络结构与实际迭代次数。'
                        a = f"该MLP有{len(layers)}个隐藏层，宽度依次为{'、'.join(map(str,layers))}，使用ReLU和Adam。最大迭代数为800，但本次实际只运行{125+v*46}次；已启用早停，实际结束原因仍需看训练日志，不能仅凭次数认定已经收敛。"
                else:
                    context = dict(train_auc=round(.96+v*.005,3), oof_auc=auc, external_validation=False,
                                   module=module, sample_source='单中心合成教学队列')
                    q = '解释训练与折外差距，并给出下一步验证建议。'
                    a = f"训练AUC为{context['train_auc']:.3f}，折外AUC为{auc:.3f}，差值{context['train_auc']-auc:.3f}，提示训练内表现更乐观。应检查模型复杂度、泄漏和调参流程，再在独立来源数据评价；没有外部验证时不应承诺部署效果。"
                add('结构化解释', f'struct-{mi}-{task}', v, module, pack(module,context,q), a,
                    origin='按确定规则生成的合成数值', tags=['OOF' if task<8 else '配置解释'])

    for task in range(10):
        for v in range(5):
            n1, n2 = 72+v*8, 128-v*3
            pos1, pos2 = 49+v*3, 24+v
            data = dict(method='KMeans', fit_features='不含target的13特征',
                        groups=[dict(cluster='簇1',n=n1,positive=pos1),dict(cluster='簇2',n=n2,positive=pos2)],
                        positive_used='只作事后画像，不用于拟合')
            if task == 0:
                q='计算两簇的观测阳性率，并说明能否当作个体概率。'
                a=f'簇1阳性率{pos1}/{n1}={pos1/n1:.1%}；簇2为{pos2}/{n2}={pos2/n2:.1%}。这是各簇历史标签比例，不是经过验证的个体患病概率。'
            elif task == 1:
                q='计算总体样本数和两簇占比。'
                a=f'总体{n1+n2}例，簇1占{n1/(n1+n2):.1%}，簇2占{n2/(n1+n2):.1%}。聚类没有等人数约束，不能因占比不同就判定算法失败。'
            elif task == 2:
                curve=[round(.15+v*.012,3), round(.13+v*.004,3), round(.10+v*.003,3)]
                data=dict(k=[2,3,4],silhouette=curve,preprocess='相同标准化和独热编码',singletons=False)
                q='按轮廓系数选k并解释分群强度。'
                a=f'候选中k=2最高，轮廓系数{curve[0]:.3f}，可作为当前比较下的首选粗分。最高值仍偏低，应结合簇规模、画像和稳定性，不能认定疾病亚型。'
            elif task == 3:
                data=dict(method='单链',sizes=[199+v*10,1],silhouette=round(.40+v*.02,2),has_singletons=True)
                q='轮廓系数较高，可以称为最佳分群吗？'
                a=f"不宜。{data['sizes'][0]}例与1例的划分含单点簇，符合单链链式效应可能产生的退化结构。轮廓系数{data['silhouette']:.2f}不能单独证明分群好，应核查单点来源并比较其他方法。"
            elif task == 4:
                e1,e2=round(.23+v*.015,3),round(.12+v*.008,3)
                data=dict(pca_explained=[e1,e2],fit_space='标准化和独热后的全部特征')
                q='二维图保留多少方差信息，能否代替高维评价？'
                a=f'前两主成分合计解释{e1+e2:.1%}方差，仍有{1-e1-e2:.1%}未显示。散点仅用于辅助查看，不能用二维距离完全代替原聚类空间评价。'
            elif task == 5:
                data=dict(k=[2,3],CH=[60+v*3,46+v],DB=[2.0+v*.03,2.3+v*.02],same_input=True)
                q='两个内部指标倾向哪个候选？'
                a=f"k=2的CH={data['CH'][0]:.1f}更高，DB={data['DB'][0]:.2f}更低，两个指标均倾向k=2。它们反映当前距离空间结构，不能转换成诊断准确率。"
            elif task == 6:
                ari=round(.12+v*.045,3)
                data=dict(ari=ari,reference='target>0',reference_used_to_fit=False)
                q='ARI能说明分群由诊断标签训练出来吗？'
                a=f'ARI={ari:.3f}是分群完成后与二元标签的对照，不能据此说模型使用了标签拟合。该值反映一致程度，也不能直接当作预测准确率。'
            elif task == 7:
                data.update(relabel_rule='按观测阳性率从高到低命名')
                q='为什么这里簇1的阳性率更高？'
                a=f'这里明确按观测阳性率排序命名，簇1的{pos1/n1:.1%}高于簇2的{pos2/n2:.1%}来自事后编号规则；原始聚类编号没有临床等级意义。'
            elif task == 8:
                data=dict(group1=dict(age=58+v,thalach=134+v),group2=dict(age=49+v,thalach=158-v),units=dict(age='岁',thalach='bpm'))
                q='描述两组画像差异，避免因果解释。'
                a=f"组1平均年龄{58+v}岁，比组2高9岁；最大心率{134+v} bpm，比组2低{24-2*v} bpm。这是分群后的描述，不能证明年龄或心率导致分群相关疾病。"
            else:
                data=dict(run_A_sizes=[n1,n2],run_B_sizes=[n1+4,n2-4],same_patients=True,label_alignment=False)
                q='仅凭两次簇大小接近，能说分群稳定吗？'
                a=f'两次大小分别为{n1}/{n2}与{n1+4}/{n2-4}，人数接近不足以证明成员一致。需要对齐标签后比较样本归属、重采样一致性和画像。'
            add('结构化解释',f'struct-cluster-{task}',v,'聚类',pack('聚类',data,q),a,origin='合成聚类证据',tags=['无监督'])

    for task in range(10):
        for v in range(5):
            cut=[.25,.5,.75]
            p1,p2=round(.11+v*.16,2),round(.19+v*.13,2)
            p=(p1+p2)/2
            band=['低风险','中风险','高风险','极高风险'][sum(p>=c for c in cut)]
            data=dict(logistic_oof=p1,forest_oof=p2,ensemble='等权概率平均',cutpoints=cut,
                      intervals='左闭右开，末档含1',positive_definition='target>0')
            if task==0:
                q='计算平均概率及档位。'; a=f'融合概率=({p1:.2f}+{p2:.2f})/2={p:.3f}，落入{band}。档位表示模型分数范围，不是确诊。'
            elif task==1:
                exact=[0,.25,.5,.75,1][v]; data=dict(probability=exact,cutpoints=cut,intervals='左闭右开，末档含1')
                b=['低风险','中风险','高风险','极高风险','极高风险'][v]
                q='这个边界值应归哪档？'; a=f'概率{exact:.2f}归入{b}；0.25、0.50和0.75分别进入更高一档，1仍归极高风险。'
            elif task==2:
                ns=[75+v*5,50+v*2,40+v,35+v*3]; positives=[8+v,14+v,27+v,30+v*2]
                data=dict(bands=['低','中','高','极高'],counts=ns,positives=positives,thresholds=cut)
                q='解释高风险与极高风险合计的样本量和阳性率。'
                n=ns[2]+ns[3]; pos=positives[2]+positives[3]
                a=f'高与极高两档合计{n}例，占总体{n/sum(ns):.1%}，实际阳性{pos}例，合并阳性率{pos/n:.1%}。合并比例用人数加权，不能直接平均两档百分比。'
            elif task==3:
                n=95+v*8; pos=7+v*2; data=dict(band='低风险',n=n,positive=pos)
                q='低风险可否排除阳性？'; a=f'低风险档中仍有{pos}/{n}例阳性，比例{pos/n:.1%}。风险档位不能作为绝对排除条件，应保留不确定性。'
            elif task==4:
                n=60+v*6; neg=3+v; data=dict(band='极高风险',n=n,negative=neg)
                q='极高风险档是否全部为阳性？'; a=f'该档阳性为{n-neg}/{n}，比例{(n-neg)/n:.1%}，仍有{neg}例阴性。极高概率也不等于确定标签。'
            elif task==5:
                lo,hi=round(.249-v*.001,3),round(.251+v*.001,3); data=dict(before=lo,after=hi,cutpoints=cut)
                q='解释档位变化是否等于风险剧增。'; a=f'概率从{lo:.3f}到{hi:.3f}仅增加{hi-lo:.3f}，因跨过0.25从低变为中风险。档位跳变来自切点，不能说个体风险突然大幅增加。'
            elif task==6:
                ns=[110+v*4,46+v,30+v,70+v*2]; data=dict(counts=ns,method='固定概率切点',cutpoints=cut)
                q='四档人数不同是否出错？'; a=f'四档人数为{ns}，采用固定概率区间，人数由分数分布决定，不要求各占25%。若要排查错误，应核对概率、切点和总数，而非强制平均人数。'
            elif task==7:
                high_n,total_n=75+v*5,240+v*10; h,t=57+v*3,144+v*5
                data=dict(profile='男性',high_and_critical=dict(count=h,n=high_n),overall=dict(count=t,n=total_n))
                q='报告高与极高合计人群的男性比例及总体对照。'
                a=f'高与极高合计人群男性占{h/high_n:.1%}，总体占{t/total_n:.1%}，相差{(h/high_n-t/total_n)*100:.1f}个百分点。该画像不能误写成仅极高风险档比例。'
            elif task==8:
                val=.75+v*.35; other=1.6+v*.2; share=val/(val+other)
                data=dict(explanation='辅助逻辑回归的高低档平均logit差分解',feature='ca',contribution=val,
                          sum_absolute_contributions=val+other,ensemble_explained_exactly=False)
                q='解释贡献份额及其适用边界。'
                a=f'ca份额为{val:.2f}/{val+other:.2f}={share:.1%}。它来自辅助逻辑回归的对数几率差分解，不能称为概率平均集成的精确个体解释，也不是临床危险权重。'
            else:
                data=dict(train_baseline=round(.32+v*.025,3),new_baseline=round(.08+v*.018,3),external_calibration=None,cutpoints=cut)
                q='是否能直接沿用原档位含义？'
                a=f"训练阳性基线为{data['train_baseline']:.1%}，新队列为{data['new_baseline']:.1%}；分布变化可能影响概率校准和档位阳性率。应做目标队列验证，不能沿用旧档位的经验阳性率。"
            add('结构化解释',f'struct-risk-{task}',v,'模型分档',pack('模型分档',data,q),a,origin='合成概率分档场景',tags=['边界' if task in (1,5) else '群体分层'])

    features=['oldpeak','thalach','age','chol','trestbps']
    for task in range(10):
        for v in range(5):
            field=features[v]; drop=round(.008+v*.011,3); auc=round(.59+v*.045,3)
            data=dict(feature=field,permutation_auc_drop=drop,univariate_oof_auc=auc)
            if task==0:
                q='分别解释这两个数字。'; a=f'{field}的置换AUC下降为{drop:.3f}，表示完整模型对它的依赖；单变量OOF AUC为{auc:.3f}，表示它独立建模的排序能力。两个数的尺度和含义不同，不能直接比大小。'
            elif task==1:
                base=.84+v*.01; after=base-drop; data=dict(feature=field,baseline_auc=round(base,3),shuffled_auc=round(after,3),scoring='ROC-AUC')
                q='计算置换重要性并解释方向。'; a=f'置换重要性={base:.3f}-{after:.3f}={drop:.3f}。打乱该列后AUC下降，说明当前模型使用了该列的信息；这个正号不是变量增大导致风险增加的方向。'
            elif task==2:
                d=round(-.002-v*.001,3); data=dict(feature=field,permutation=d,repeats=1)
                q='负重要性是否是保护作用？'; a=f'重要性{d:.3f}表示这一次打乱后AUC略升，可能源于波动、冗余或噪声。只置换1次不足以判断稳定贡献，更不能解释为保护效应。'
            elif task==3:
                data=dict(feature=field,permutation=round(.001+v*.0005,4),univariate_auc=round(.74+v*.015,3),correlated_partner='已存在于完整模型')
                q='单变量强而完整模型依赖弱，该怎么解释？'
                a=f"{field}单变量AUC为{data['univariate_auc']:.3f}，置换下降仅{data['permutation']:.4f}，可能与其他变量信息重复。不能仅依据低置换重要性否认它的独立区分信号。"
            elif task==4:
                pm,nm,sd=57+v*2,51+v,12+v; data=dict(feature='示例连续变量',unit='已约定同一单位',positive_mean=pm,negative_mean=nm,pooled_sd=sd)
                q='计算均值差和Cohen d。'; a=f'阳性减阴性差值为{pm-nm}个单位，d=({pm}-{nm})/{sd}={(pm-nm)/sd:.3f}。正号说明阳性均值更高，属于标准化组间描述，不等于因果效应或显著性结论。'
            elif task==5:
                rho=round(-.25-v*.07,2); data=dict(first='年龄',second='最大心率',spearman=rho,p_value=None)
                q='解释相关方向，能否说显著？'; a=f'Spearman ρ={rho:.2f}，表示当前样本年龄越高时最大心率倾向越低。未提供检验或区间，不能称为统计学显著，也不能据此推断因果。'
            elif task==6:
                data=dict(feature='cp',kind='categorical',positive_mean=None,negative_mean=None,univariate_auc=auc)
                q='为什么不能用平均类别编号解释方向？'; a=f'cp为分类变量，平均编码不具备稳定临床意义。单变量AUC {auc:.3f}描述分类字段的区分力，方向应查看各类别的频数、阳性率和编码定义。'
            elif task==7:
                data=dict(feature='thal',codes={'3':'正常','6':'固定缺损','7':'可逆缺损'},permutation_auc_drop=drop,legacy_ui_label='地中海贫血')
                q='写一句字段解释并纠正旧标签。'; a=f'thal在给定字典中为核素灌注试验结果，当前置换AUC下降{drop:.3f}。历史界面“地中海贫血”标签不符合本轮字典，不应据此诊断贫血。'
            elif task==8:
                base=round(.86+v*.009,3); ablate=round(base-.003+v*.001,3); data=dict(feature=field,full_oof_auc=base,removed_oof_auc=ablate,paired_ci=None,same_splits=True)
                q='删变量后是否有可靠改善？'; a=f'删除{field}后AUC从{base:.3f}变为{ablate:.3f}，点估计差{ablate-base:+.3f}。差异很小且无配对区间，尚不能确认可靠改善；应补充重复验证与校准比较。'
            else:
                ns=[40+v*4,50+v*2]; missing=[4+v,1+v]
                data=dict(feature='ca',positive=dict(n=ns[0],missing=missing[0]),negative=dict(n=ns[1],missing=missing[1]),mechanism=None)
                q='解释两组缺失比例是否需要关注。'; a=f'阳性组缺失{missing[0]}/{ns[0]}={missing[0]/ns[0]:.1%}，阴性组{missing[1]}/{ns[1]}={missing[1]/ns[1]:.1%}。比例不同提示需核查缺失模式，不能仅凭比例认定MAR或MNAR。'
            add('结构化解释',f'struct-feature-{task}',v,'特征洞察',pack('特征洞察',data,q),a,origin='合成特征证据',tags=['预测解释'])

    for task in range(10):
        for v in range(5):
            a1,a2=round(.86+v*.01,3),round(.867+v*.009,3)
            data=dict(models={'逻辑回归':a1,'随机森林':a2},metric='ROC-AUC',same_features=True,same_oof_split=True,paired_ci=None)
            if task==0:
                q='哪一个点估计更高，能否证明更优？'; a=f'随机森林AUC为{a2:.3f}，逻辑回归为{a1:.3f}，点差{a2-a1:.3f}。未给配对差异区间，不能证明两者性能存在可靠差异。'
            elif task==1:
                data.update(same_features=False,logistic_features=2,forest_features=13)
                q='能把差异都归功于模型类型吗？'; a=f'不能。逻辑回归使用2个特征、随机森林13个，AUC分别为{a1:.3f}和{a2:.3f}，模型与输入信息同时改变。应统一特征、数据和折划分后再比较模型类型。'
            elif task==2:
                b1,b2=round(.12+v*.008,3),round(.14+v*.006,3); data=dict(auc={'A':a1,'B':a2},brier={'A':b1,'B':b2},same_evaluation=True)
                q='AUC与Brier选择不同模型时如何解释？'; a=f'B的AUC {a2:.3f}略高，A的Brier {b1:.3f}低于B的{b2:.3f}，排序和概率误差各有侧重。模型选择应结合输出用途，不能只凭单项宣布全面胜出。'
            elif task==3:
                data=dict(model_A=dict(threshold=.3,sensitivity=.92-v*.01,specificity=.68+v*.01),model_B=dict(threshold=.7,sensitivity=.64+v*.01,specificity=.95-v*.005))
                q='两模型阈值不同，敏感度能直接公平比较吗？'; a=f"A在0.3阈值敏感度{data['model_A']['sensitivity']:.1%}，B在0.7为{data['model_B']['sensitivity']:.1%}；差异包含决策阈值影响。可以描述各自操作点，但公平比较需统一目标特异度、阈值政策或代价。"
            elif task==4:
                n=200+v*20; pos=60+v*5; data=dict(n=n,positive=pos,ap=round(.65+v*.03,3))
                q='解释AP相对于阳性基线。'; a=f"样本阳性比例{pos/n:.1%}，AP为{data['ap']:.3f}；在当前队列中高于无信息排序的预期基线。基线会随队列变化，不能跨阳性比例忽略分布直接比较。"
            elif task==5:
                diff=.008+v*.002; lower=-.022+v*.001; upper=.038+v*.002
                data=dict(paired_auc_difference=round(diff,3),ci95=[round(lower,3),round(upper,3)],method='按患者配对bootstrap')
                q='根据差值区间说明证据强弱。'; a=f'AUC差点估计{diff:.3f}，95%区间[{lower:.3f}, {upper:.3f}]跨0，当前证据不足以确认稳定优势。不能把不显著解释为两模型等效。'
            elif task==6:
                n=100+v*20; tp=24+v*2; fp=12+v; t=.2+v*.1; nb=tp/n-fp/n*t/(1-t)
                data=dict(n=n,TP=tp,FP=fp,threshold=round(t,1),policy='概率达到阈值后复核')
                q='计算该阈值的决策净获益。'; a=f'NB={tp}/{n}-{fp}/{n}×{t:.1f}/(1-{t:.1f})={nb:.4f}。该指标依赖阈值代价解释，还应与全部复核和全部不复核比较，不能当作真实治疗获益。'
            elif task==7:
                n1,n2=50+v*10,150+v*10; auc1,auc2=.78+v*.01,.86+v*.008
                data=dict(cohorts=[dict(n=n1,auc=round(auc1,3)),dict(n=n2,auc=round(auc2,3))],individual_predictions_available=False)
                q='能按人数加权AUC得到合并队列AUC吗？'; a=f'两队列分别{n1}和{n2}例，AUC为{auc1:.3f}和{auc2:.3f}。人数加权只能形成分组分数的汇总量，不能替代合并样本两两排序的AUC；需要个体概率和标签重算。'
            elif task==8:
                data=dict(oof_auc_round1=a1,rerun_auc=a2,seed_before=42,seed_after=71+v,other_changes=None)
                q='重跑分数不同是否算法有错误？'; a=f'随机种子从42变为{71+v}，AUC从{a1:.3f}变为{a2:.3f}，可能来自划分或训练随机性。先固定版本、数据和全部参数复现，再查差异，不能仅据分数变化断言计算错误。'
            else:
                data=dict(model_A=dict(auc=a1,latency_ms=25+v*3),model_B=dict(auc=a2,latency_ms=160+v*15),max_latency_ms=100)
                q='给出兼顾精度和延迟的选择建议。'; a=f"A延迟{25+v*3} ms满足100 ms约束，B为{160+v*15} ms超出；AUC点差仅{a2-a1:.3f}。可先以A进行后续验证，同时检查延迟测量口径和业务指标，不能仅为微小AUC差忽略硬约束。"
            add('结构化解释',f'struct-compare-{task}',v,'同口径比较',pack('模型比较',data,q),a,origin='合成配对比较场景',tags=['比较口径'])
