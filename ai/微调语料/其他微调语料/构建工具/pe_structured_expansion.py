"""PE + Few-shot扩充的210个结构化任务，包含复合计算和反事实条件。"""
import json
import math


def build_case(module, task, v):
    """返回完整业务输入、核对后的答案、可独立复算的数值断言。"""
    u=v+1
    checks=[]
    mi={'逻辑回归':0,'随机森林':1,'神经网络MLP':2}.get(module,0)
    if module in ('逻辑回归','随机森林','神经网络MLP'):
        tp,fn,tn,fp=81+u*7+mi*3,13+u*2,127+u*5,18+u+mi
        sen,spec=tp/(tp+fn),tn/(tn+fp)
        n=tp+fn+tn+fp
        data=dict(TP=tp,FN=fn,TN=tn,FP=fp,n=n,threshold=.45,validation='患者独立的合成OOF场景')
        if task==0:
            ba=(sen+spec)/2; acc=(tp+tn)/n
            q='计算平衡准确率和普通准确率，并说明二者为何可能不同。'
            a=f'平衡准确率=({sen:.4f}+{spec:.4f})/2={ba:.1%}，普通准确率=({tp}+{tn})/{n}={acc:.1%}。前者给两类召回率相同权重，后者按各类人数加权，因此数值可能不同。'
            checks=[dict(formula='balanced_accuracy',args=[tp,fn,tn,fp],value=ba,display=f'{ba:.1%}')]
        elif task==1:
            k=3+u; data['change']='同一标签和阈值政策下，复核规则将k个原假阴性纠正为真阳性，其他格不变'; data['k']=k
            after=(tp+k)/(tp+fn)
            q='在该反事实条件下，给出新的敏感度与假阴性人数。'
            a=f'新TP={tp+k}、FN={fn-k}，阳性分母仍为{tp+fn}；敏感度从{sen:.1%}升到{after:.1%}。阴性预测相关计数和特异度不变。该结果来自给定反事实，不能称为实际改进实验。'
            checks=[dict(formula='ratio',args=[tp+k,tp+fn],value=after,display=f'{after:.1%}')]
        elif task==2:
            prevalence=.08+u*.04; ppv=sen*prevalence/(sen*prevalence+(1-spec)*(1-prevalence))
            data['target_prevalence']=round(prevalence,2);data['assumption']='仅作贝叶斯教学推算：敏感度特异度在新人群保持不变'
            q='按给定不变假设估算目标队列PPV，并说明假设限制。'
            a=f'估算PPV=[{sen:.4f}×{prevalence:.2f}]/[{sen:.4f}×{prevalence:.2f}+(1-{spec:.4f})×(1-{prevalence:.2f})]={ppv:.1%}。人群阳性比例变化会影响PPV；这里没有验证敏感度、特异度可迁移，不能当作目标队列实测值。'
            checks=[dict(formula='bayes_ppv',args=[sen,spec,prevalence],value=ppv,display=f'{ppv:.1%}')]
        elif task==3:
            f2=5*tp/(5*tp+4*fn+fp)
            q='若演示中更重视召回，请计算F2并解释与F1的侧重区别。'
            a=f'F2=5TP/(5TP+4FN+FP)={f2:.3f}，比F1更重视召回。它仍依赖当前阈值，不能表达全部阴性样本的收益或概率校准。'
            checks=[dict(formula='f2',args=[tp,fn,fp],value=f2,display=f'{f2:.3f}')]
        elif task==4:
            q='若按相同错误率扩展到1000例，预计需要复核多少例、漏检多少例？请标成期望值。'
            referrals=(tp+fp)/n*1000; misses=fn/n*1000
            a=f'在样本比例与错误率保持不变的教学假设下，1000例中预计{referrals:.1f}例被判阳性进入复核、{misses:.1f}例漏检。小数表示期望数量，不是实际患者计数，也不能据此承诺现场负荷。'
            checks=[dict(formula='scale',args=[tp+fp,n,1000],value=referrals,display=f'{referrals:.1f}')]
        elif task==5:
            cfn,cfp=4+u,1; old_cost=cfn*fn+cfp*fp; new_cost=cfn*(fn-4)+cfp*(fp+12)
            data.update(lower_threshold=dict(TP=tp+4,FN=fn-4,TN=tn-12,FP=fp+12),error_cost=dict(FN=cfn,FP=cfp))
            q='按给定错误代价比较两个操作点。'
            a=f'原错误代价={cfn}×{fn}+{fp}={old_cost}；较低阈值代价={cfn}×{fn-4}+{fp+12}={new_cost}，降低{old_cost-new_cost}个约定代价单位。结论仅在这套代价与相同队列下成立，仍需检查资源容量。'
            checks=[dict(formula='linear_cost',args=[cfn,fn,cfp,fp],value=old_cost,display=str(old_cost))]
        elif task==6:
            bins=[dict(n=35+u*4,p=.2,events=9+u),dict(n=65+u*3,p=.7,events=39+u*2)]
            ece=sum(b['n']*abs(b['p']-b['events']/b['n']) for b in bins)/sum(b['n'] for b in bins)
            data=dict(bins=bins,metric='按人数加权的分箱平均绝对校准差ECE',definition='sum(n_bin*abs(mean_prediction-positive_fraction))/sum(n_bin)')
            q='计算此分箱定义下的ECE，能否替代Brier？'
            a=f'根据两箱人数权重，ECE={ece:.4f}。它依赖分箱方式，和逐个样本平方误差的Brier不同；没有个体概率和标签时不能由此反推出Brier。'
            checks=[dict(formula='ece',args=bins,value=ece,display=f'{ece:.4f}')]
        elif task==7:
            p=[round(.2+.07*u,3),round(.37+.03*u,3),round(.56+.02*u,3)]; avg=sum(p)/3
            data=dict(patient_id='合成患者',repeated_oof_predictions=p,independent_patient_count=1)
            q='重复交叉验证的三个预测应算三个独立患者吗？如先平均，结果是多少？'
            a=f'三个值对应同一患者，不能当作3名独立患者。先按患者平均得到{avg:.4f}；后续AUC或区间需要明确评价单位与重复汇总方案。'
            checks=[dict(formula='mean',args=p,value=avg,display=f'{avg:.4f}')]
        elif task==8:
            if mi==0:
                b1,b2=.35+.1*u,-.15-.04*u; ratio=math.exp(b1-b2)
                data=dict(cp_A=b1,cp_B=b2,encoding='完整独热+截距+L2，其他变量保持不变',contrast='同一模型cp=A与cp=B的logit差')
                q='在同一模型内比较两类别的拟合优势，不要臆造参考组。'
                a=f'类别A相对B的拟合对数优势差为{b1-b2:.3f}，对应优势倍数exp({b1-b2:.3f})={ratio:.3f}。这使用同一模型两系数之差，没有为单系数指定参照组，也未提供标准推断区间。'
                checks=[dict(formula='exp_difference',args=[b1,b2],value=ratio,display=f'{ratio:.3f}')]
            elif mi==1:
                vals=[.03+u*.01,.05+u*.005,.04]; total=sum(vals)
                data=dict(encoded_cp_mdi=vals,whole_model_mdi_sum=1,permutation_auc_drop=.018+u*.002)
                q='汇总同源MDI并解释能否与置换下降直接比数值。'
                a=f'cp独热列MDI合计{total:.3f}。MDI是训练树分裂贡献份额，置换AUC下降是验证评分变化，两种尺度不同，不能把两者相加或直接比大小。'
                checks=[dict(formula='sum',args=vals,value=total,display=f'{total:.3f}')]
            else:
                data=dict(epochs=[20,40,60],train_loss=[.41-u*.01,.26-u*.01,.15-u*.01],validation_loss=[.42,.38+u*.005,.43+u*.01])
                q='按给定验证损失选择三个检查点之一，并解释趋势。'
                a=f'三个检查点中第40轮验证损失{.38+u*.005:.3f}最低；训练损失继续下降而60轮验证损失升高，提示继续训练可能过拟合。应选定早停规则后评价，不能用最终测试集再挑检查点。'
        else:
            pA,pB=45+u*5,55+u*4; hitA,hitB=34+u*3,38+u*3
            data=dict(group_A=dict(positive=pA,TP=hitA),group_B=dict(positive=pB,TP=hitB),threshold=.45,ci=None)
            gap=hitA/pA-hitB/pB
            q='比较两个亚组的敏感度，能称公平性已通过吗？'
            a=f'A敏感度{hitA/pA:.1%}，B为{hitB/pB:.1%}，A减B差{gap*100:.1f}个百分点。这里只能报告点差，没有区间、误报率和代表性信息，不能宣布公平性通过。'
    elif module=='聚类':
        n1,n2=48+u*9,170+u*7; pos1,pos2=31+u*3,28+u*2
        data=dict(method='KMeans',groups=[dict(n=n1,positive=pos1),dict(n=n2,positive=pos2)],target_in_fit=False)
        if task==0:
            rate=(pos1+pos2)/(n1+n2); naive=(pos1/n1+pos2/n2)/2
            q='总体阳性率能否用两个簇百分比直接平均？'
            a=f'总体为{pos1+pos2}/{n1+n2}={rate:.1%}，而两簇比例直接平均为{naive:.1%}。簇大小不同，直接平均改变了权重，应使用合计分子分母。'
            checks=[dict(formula='ratio',args=[pos1+pos2,n1+n2],value=rate,display=f'{rate:.1%}')]
        elif task==1:
            data=dict(A=dict(silhouette=.21+u*.01,sizes=[n1,n2]),B=dict(silhouette=.48+u*.01,sizes=[n1+n2-1,1]))
            q='候选B轮廓更高，演示推荐它是否充分？'
            a=f'B为{n1+n2-1}:1单点划分；较高轮廓分数不足以推荐。A簇规模更可供画像，但还需稳定性与异常核查，不能自动把任一候选视作疾病亚型。'
        elif task==2:
            dx,dy=1+u*.25,.5+u*.1; d2=dx*dx+dy*dy
            data=dict(standardized_numeric_delta=[dx,dy],categorical_mismatch=0,metric='欧氏距离平方')
            q='计算两个已标准化连续变量对平方距离的合计贡献。'
            a=f'平方距离贡献为{dx:.2f}²+{dy:.2f}²={d2:.4f}。这是变换后特征空间的数值，不是临床风险差，也不能直接解释成原始年龄或血压单位。'
            checks=[dict(formula='squared_norm',args=[dx,dy],value=d2,display=f'{d2:.4f}')]
        elif task==3:
            labels=[1]*(4+u)+[2]*(6+u); swapped=[2]*(4+u)+[1]*(6+u)
            data=dict(run_A_labels=labels,run_B_labels=swapped,sample_order='一致')
            q='仅交换标签编号是否意味着分群完全变了？'
            a='两次每对样本的同簇关系完全一致，仅簇名交换；ARI为1。簇编号没有固有顺序，不能按标签数值逐个不相等就说不稳定。'
        elif task==4:
            e1,e2=.28+u*.01,.17+u*.005; data=dict(explained_variance=[e1,e2],visual_overlap=True)
            q='二维图重叠能否推翻高维全部结构？'
            a=f'二维保留{e1+e2:.1%}方差。重叠只反映这两个主成分投影，不能推断全部高维空间完全无结构；需要结合原空间指标。'
            checks=[dict(formula='sum',args=[e1,e2],value=e1+e2,display=f'{e1+e2:.1%}')]
        elif task==5:
            data.update(relabelled_by_positive_rate=True,new_patient_target=None)
            q='若新患者加入后原簇阳性率变化，可以靠重新编号保持同一临床档位吗？'
            a=f'当前两簇阳性率为{pos1/n1:.1%}和{pos2/n2:.1%}，编号来自这批已知标签排序。新患者无标签，重新编号只改名称，不能确保跨批临床档位一致；应保存模型与簇中心及命名版本。'
        elif task==6:
            ari=[.15+u*.01,.24+u*.01,.21+u*.01]; data=dict(k=[2,3,4],ari_against_target=ari,k_chosen_by='同一数据上的ARI最大值')
            q='此时还能把最后的ARI称为完全独立的外部检验吗？'
            a=f'k=3的ARI {ari[1]:.2f}最高，但target已用于选择k，最终在同一标签上的评价存在选择偏差。它不再是完全独立检验，应在另一个保留队列评价。'
        elif task==7:
            stay=165+u*7; total=190+u*10; rate=stay/total
            data=dict(label_alignment=True,n=total,same_cluster_after_alignment=stay)
            q='计算对齐后的成员保持率，是否等同于ARI？'
            a=f'成员保持率{stay}/{total}={rate:.1%}。这是按对齐标签比较的个体比例，不是校正随机一致性的ARI，两者应分别计算和命名。'
            checks=[dict(formula='ratio',args=[stay,total],value=rate,display=f'{rate:.1%}')]
        elif task==8:
            m1,m2=59+u,48+u; overall=(n1*m1+n2*m2)/(n1+n2)
            data=dict(groups=[dict(n=n1,mean_age=m1),dict(n=n2,mean_age=m2)],missing_age=0)
            q='由簇均值复算总体平均年龄，为什么不能简单平均？'
            a=f'总体年龄=({n1}×{m1}+{n2}×{m2})/{n1+n2}={overall:.2f}岁。每组样本量不同，必须按人数加权；这里年龄无缺失才可使用这些人数。'
            checks=[dict(formula='weighted_mean',args=[[n1,m1],[n2,m2]],value=overall,display=f'{overall:.2f}')]
        else:
            data=dict(method='单链层次聚类',training_rows=210+u*20,saved_predict_interface=False,new_rows=5+u)
            q='能否声称像KMeans一样已经对新样本直接predict？'
            a=f'这里仅给出训练{210+u*20}例的层次聚类，没有新样本predict接口或实际执行结果。不能声称已给{5+u}例完成分配；需要定义并验证新样本归簇方案。'
    elif module=='模型分档':
        lo=.25; p=round(.249+u*.0002,4)
        data=dict(probability=p,cutpoints=[.25,.5,.75],intervals='左闭右开，最后一档含1')
        if task==0:
            w=.6; p1=.36+u*.03;p2=.71+u*.02; ens=w*p1+(1-w)*p2
            data=dict(logistic=p1,forest=p2,weights=[w,1-w],cutpoints=[.25,.5,.75])
            q='按声明权重计算融合分数，不要套用默认等权。'
            a=f'融合概率=0.6×{p1:.2f}+0.4×{p2:.2f}={ens:.3f}，归{band(ens)}。这里明确使用0.6/0.4，不应套用默认平均。'
            checks=[dict(formula='weighted_mean',args=[[w,p1],[1-w,p2]],value=ens,display=f'{ens:.3f}')]
        elif task==1:
            q='界面四舍五入为0.25时，按原始值判档是否相同？'
            a=f'原始p={p:.4f}小于0.25，应归低风险；显示成0.25不改变实际比较。应保留原始值判档，不能用舍入显示反向修改归档。'
        elif task==2:
            high_n,critical_n=41+u*3,67+u*4;hp,cp=26+u*2,57+u*3; rate=(hp+cp)/(high_n+critical_n)
            data=dict(high=dict(n=high_n,positive=hp),critical=dict(n=critical_n,positive=cp))
            q='计算高与极高合计中阴性人数及阳性率。'
            a=f'合计{high_n+critical_n}例，阳性{hp+cp}、阴性{high_n+critical_n-hp-cp}；阳性率{rate:.1%}。该合并比例不能写成任一单档的比例。'
            checks=[dict(formula='ratio',args=[hp+cp,high_n+critical_n],value=rate,display=f'{rate:.1%}')]
        elif task==3:
            n1,n2=88+u*9,52+u*7; p1,p2=9+u*2,14+u*2; fn=p1+p2
            data=dict(low=dict(n=n1,positive=p1),medium=dict(n=n2,positive=p2),total_positives=145+u*8,review_policy='只复核高和极高')
            q='按该复核政策有多少历史阳性未进入复核？'
            a=f'低与中档共{fn}例阳性不进入复核，占全部阳性{fn/(145+u*8):.1%}。这是所给政策下的历史漏入复核量，低档不能等同于无病。'
        elif task==4:
            data=dict(logistic_oof=.2+u*.1,forest_oof=None,ensemble_policy='必须有两个概率，未定义降级')
            q='随机森林缺失时可否直接用现有概率标成集成结果？'
            a=f'只能看到逻辑回归概率{.2+u*.1:.2f}，当前政策未定义单模型降级，不能标成两模型集成。应补齐随机森林结果或明确切换为单模型并更新版本说明。'
        elif task==5:
            data=dict(cutpoints_before=[.25,.5,.75],cutpoints_after=[.2,.45,.7],p=round(.46+u*.01,2),clinical_labels_unchanged=True)
            q='档位变化代表患者健康状态发生变化吗？'
            prob=data['p'];a=f'p={prob:.2f}在旧切点归{band(prob)}，在新切点归高风险。这里变化来自分档政策，临床标签没有改变，不能写成健康状态恶化。'
        elif task==6:
            predicted=.79+u*.01; observed=.63+u*.02; data=dict(band='极高',mean_prediction=predicted,observed_positive_fraction=observed,n=100+u*20)
            q='描述此档的预测与观察差距。'
            a=f'平均预测{predicted:.1%}，观察阳性比例{observed:.1%}，相差{(predicted-observed)*100:.1f}个百分点，提示该箱内预测偏高。没有区间不能断言显著，且单档差距不能替代整体校准。'
        elif task==7:
            high=75+u*9; valid=high-6-u; positive=42+u*4
            data=dict(high_and_critical_n=high,ca_valid=valid,ca_gt_zero=positive,profile_denominator='全体高和极高样本')
            q='比较画像分母与有效值分母，分别报告。'
            a=f'按画像约定，全体分母比例{positive}/{high}={positive/high:.1%}；只在ca有效者中比例{positive}/{valid}={positive/valid:.1%}。应同时说明{high-valid}例缺失，避免混用两种口径。'
        elif task==8:
            xs=[.12+u*.02,.38+u*.02]; meanp=sum(xs)/2
            meanlogit=sum(math.log(x/(1-x)) for x in xs)/2; logitmean=math.log(meanp/(1-meanp))
            data=dict(probabilities=xs,claim='logit(mean(p))恒等于mean(logit(p))')
            q='用给定两概率检查该恒等式。'
            a=f'logit(mean(p))={logitmean:.4f}，mean(logit(p))={meanlogit:.4f}，二者不同。线性分解对应平均线性预测器或平均logit，不能未经推导替代平均概率的logit。'
            checks=[dict(formula='logit_mean',args=xs,value=logitmean,display=f'{logitmean:.4f}')]
        else:
            data=dict(new_cases=12+u*7,true_labels_available=False,previous_critical_positive_rate=.9)
            q='能为本批直接填写90%真实阳性率吗？'
            a=f'{12+u*7}例新样本没有标签，只能输出预测概率和档位，无法计算本批真实阳性率。旧队列90%不能作为新批实测结果。'
    elif module=='特征洞察':
        if task==0:
            raw=[.012+u*.002,-.004,.016+u*.001];mean=sum(raw)/3
            data=dict(feature='oldpeak',permutation_repeats=raw,score='AUC下降')
            q='计算平均依赖度并讨论负的一次置换。'
            a=f'三次平均AUC下降{mean:.4f}；一次为负表示该次打乱后AUC略升，不是保护作用。应保留重复波动，不能只挑最大的下降。'
            checks=[dict(formula='mean',args=raw,value=mean,display=f'{mean:.4f}')]
        elif task==1:
            data=dict(A=dict(single_auc=.75+u*.01,permutation=.002),B=dict(single_auc=.65+u*.01,permutation=.04),correlation=True)
            q='如何给A和B不同角色命名，避免强行排一个总名次？'
            a=f'A单变量AUC{.75+u*.01:.2f}更高，B完整模型置换依赖0.040更高。应分别称独立判别力和模型依赖度，相关信息可能互相替代，不能把两个量混成统一医学排名。'
        elif task==2:
            n1,n2=55+u*5,79+u*6; sd1,sd2=8+u,10+u; m1,m2=57+u,51+u*.5
            pooled=math.sqrt(((n1-1)*sd1**2+(n2-1)*sd2**2)/(n1+n2-2));d=(m1-m2)/pooled
            data=dict(positive=dict(n=n1,mean=m1,sd=sd1),negative=dict(n=n2,mean=m2,sd=sd2),effect_definition='阳性减阴性，按自由度合并标准差')
            q='从两组样本量和标准差计算Cohen d。'
            a=f'合并标准差为{pooled:.4f}，d=({m1:.1f}-{m2:.1f})/{pooled:.4f}={d:.3f}。这是标准化差异，未提供置信区间，不能据此宣称因果或显著。'
            checks=[dict(formula='cohen_d',args=[n1,m1,sd1,n2,m2,sd2],value=d,display=f'{d:.3f}')]
        elif task==3:
            raw=[.7+u*.1,-.3-u*.02,.5]; shares=[x/sum(abs(a) for a in raw) for x in raw]
            data=dict(signed_contributions=raw,normalizer='所有特征贡献绝对值之和')
            q='为什么带符号份额不一定合计100%？计算第一项。'
            a=f'第一项份额为{shares[0]:.1%}。分母使用绝对值之和，而分子保留符号，因此带符号份额合计{sum(shares):.1%}，无需等于100%；不能把负贡献删去后仍沿用原解释。'
        elif task==4:
            data=dict(spearman_A=round(-.31-u*.04,2),spearman_B=round(.19+u*.03,2),tests=None)
            q='绝对相关更高是否就是预测更重要？'
            a=f"A相关绝对值{abs(data['spearman_A']):.2f}大于B的{data['spearman_B']:.2f}，但相关矩阵描述变量间关系，不是与标签的判别力或模型贡献排名。需要对应的预测评价。"
        elif task==5:
            data=dict(feature='ca',n=220+u*15,missing=10+u*2,mdi=.14+u*.01,measurement_stage='确诊流程后采集',deployment='检查前筛查')
            q='高重要性是否代表该部署阶段可以使用？'
            a=f'ca的MDI为{.14+u*.01:.2f}，但该字段在确诊流程后才取得，与检查前筛查可用信息不一致。部署阶段的信息可得性优先，需移除或调整任务后重新验证。'
        elif task==6:
            vals=[-.008+.002*u,.001,.003];mean=sum(vals)/3
            data=dict(feature='restecg',permutation_auc_drop=vals,metric='同折同次评价')
            q='报告均值方向，可以说特征无医学价值吗？'
            a=f'平均AUC下降{mean:+.4f}，接近零且存在符号波动，当前模型依赖不稳定。不能从这组置换结果推广为该特征没有医学价值。'
            checks=[dict(formula='mean',args=vals,value=mean,display=f'{mean:+.4f}')]
        elif task==7:
            data=dict(field='thal',mapping={'3':'正常','6':'固定缺损','7':'可逆缺损'},new_value=u-1,unknown_policy='先核查特殊值')
            q='看到新值时能套用旧界面医学标签吗？'
            a=f'新值{u-1}不在给定3/6/7映射内，应核查特殊值和数据来源。不能按旧界面标签把它诊断为贫血，也不能擅自归到正常类。'
        elif task==8:
            data=dict(full=dict(auc=.86+u*.01,brier=.13),removed=dict(auc=.861+u*.01,brier=.16+u*.005),same_patients=True)
            q='删变量后AUC微升，能说全面更好吗？'
            a=f'AUC仅升0.001，Brier从0.130变为{.16+u*.005:.3f}，概率误差更大。不能宣布全面改善；应结合区间、校准和应用目标评估取舍。'
        else:
            counts=[15+u,25+u,30+u,70+u]
            mean_code=sum((i+1)*count for i,count in enumerate(counts))/sum(counts)
            data=dict(categorical='cp',valid_codes=[1,2,3,4],category_counts=counts,mean_code=mean_code)
            q='能把平均胸痛编码作为连续危险程度吗？'
            a=f"平均编码{mean_code:.3f}依赖任意编号，不能代表连续严重程度。应报告各类频数{data['category_counts']}，结合类别字典比较阳性率。"
    else:
        a1=.83+u*.012;a2=a1+.006
        data=dict(A_auc=a1,B_auc=a2,same_patients=True,same_features=True)
        if task==0:
            ea,eb=36+u*3,28+u*2; rel=(ea-eb)/ea
            data=dict(A_errors=ea,B_errors=eb,n=250+u*25,same_labels=True)
            q='区分错误数相对下降与准确率绝对提升。'
            a=f'错误数从{ea}到{eb}，相对下降{rel:.1%}；准确率绝对提升{(ea-eb)/(250+u*25)*100:.1f}个百分点。二者分母不同，不能混为同一个百分比。'
            checks=[dict(formula='ratio',args=[ea-eb,ea],value=rel,display=f'{rel:.1%}')]
        elif task==1:
            data.update(A_specificity=.88,B_specificity=.72,A_threshold=.7,B_threshold=.3)
            q='在误报负担不同的操作点，怎样提出公平比较方案？'
            a=f'A特异度88%、B为72%，AUC分别{a1:.3f}/{a2:.3f}。应在相同目标特异度或统一代价规则下比较召回，同时保留总体曲线；不能只看不同阈值的敏感度宣布胜出。'
        elif task==2:
            b,c=8+u,17+u*2; m=b+c; p=min(1.,2*sum(math.comb(m,k) for k in range(min(b,c)+1))/2**m)
            data=dict(A_correct_B_wrong=b,A_wrong_B_correct=c,test='双侧精确McNemar：2×Binomial(n=b+c,p=.5)下侧尾',same_patients=True)
            q='按所给定义计算配对分类差异p值，并限制解释范围。'
            a=f'不一致对为{b}与{c}，双侧精确p={p:.4f}。这是配对正确/错误差异检验，不是AUC差异检验，也不能说明临床重要性或因果。'
            checks=[dict(formula='exact_mcnemar',args=[b,c],value=p,display=f'{p:.4f}')]
        elif task==3:
            fpr=.06+u*.01; data=dict(FPR=fpr,actual_negatives=1000,assumption='同错误率期望估计')
            q='估计1000名实际阴性中的误报，而不是全队列中的误报。'
            a=f'预计误报为1000×{fpr:.2f}={1000*fpr:.0f}例，分母是实际阴性1000人。若1000为全队列，还需阳性比例才能估算。'
        elif task==4:
            data.update(A_ci=[a1-.04,a1+.04],B_ci=[a2-.03,a2+.03],paired_difference_ci=None)
            q='两个AUC各自区间重叠，能直接推断配对差异检验吗？'
            a=f'两模型点差0.006；各自区间重叠不能替代配对差异区间或检验，因为两模型在相同患者上的结果相关。应直接对配对差值估计不确定性。'
        elif task==5:
            n=260+u*20;t=.3;tp1,fp1=85+u*6,28+u;tp2,fp2=tp1+5,fp1+7;delta=5/n-7/n*t/(1-t)
            data=dict(n=n,threshold=t,A=dict(TP=tp1,FP=fp1),B=dict(TP=tp2,FP=fp2),same_population=True)
            q='计算B相对A的净获益差。'
            a=f'净获益差=5/{n}-7/{n}×0.3/0.7={delta:.4f}，在此代价解释下B点估计更高。该差不能外推为真实治疗效果，还需与基准政策及不确定性比较。'
            checks=[dict(formula='net_benefit_difference',args=[5,7,n,t],value=delta,display=f'{delta:.4f}')]
        elif task==6:
            data=dict(train_auc=.92+u*.01,external_auc=.75+u*.02,preprocess_fixed=True,external_source='合成新机构')
            q='这种变化更适合称为哪个验证问题，如何组织展示？'
            a=f'训练AUC{.92+u*.01:.3f}，新机构AUC{.75+u*.02:.3f}，提示需研究外部泛化下降。应分开报告来源和评价口径，检查人群、测量和校准变化，不能用训练分数遮盖外部结果。'
        elif task==7:
            n1,n2=60+u*10,160+u*20;correct1,correct2=48+u*8,128+u*15;acc=(correct1+correct2)/(n1+n2)
            data=dict(cohort_A=dict(n=n1,correct=correct1),cohort_B=dict(n=n2,correct=correct2),same_threshold=True,nonoverlapping=True)
            q='这次是准确率而非AUC，能按人数合并吗？'
            a=f'两队列不重叠且阈值相同，可合计正确数得到{correct1+correct2}/{n1+n2}={acc:.1%}。准确率能这样汇总，不意味着AUC也能用同一人数加权法合并。'
            checks=[dict(formula='ratio',args=[correct1+correct2,n1+n2],value=acc,display=f'{acc:.1%}')]
        elif task==8:
            data=dict(run_A_seed=42,run_B_seed=80+u,A_auc=a1,B_auc=a2,also_changed=['数据清洗版本'])
            q='可以把重跑差异全部归因于随机种子吗？'
            a=f'种子与清洗版本同时改变，AUC由{a1:.3f}到{a2:.3f}；不能把变化全部归因于种子。应控制清洗和参数，再逐项改变因素比较。'
        else:
            limit=120;fast=75+u*5;slow=170+u*20
            data=dict(A_latency_ms=fast,B_latency_ms=slow,limit_ms=limit,A_auc=a1,B_auc=a2,measurement='相同请求批量、均为P95')
            q='写一句可用于demo选型的取舍说明。'
            a=f'A的P95延迟{fast} ms满足{limit} ms要求，B为{slow} ms超限；B的AUC只高0.006。演示可优先验证A，并保留质量指标对照，不能用均值延迟替换这里的P95口径。'
    prompt='扩充合成场景；全部数值仅为教学条件。\n模块：'+module+'\n结构化结果：\n'+json.dumps(data,ensure_ascii=False)+'\n任务：'+q
    return prompt,a,checks


def band(p):
    return ['低风险','中风险','高风险','极高风险'][sum(p>=x for x in (.25,.5,.75))]
