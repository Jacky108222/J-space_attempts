"""Scientific figures from raw per-layer diagnostics and paired trials."""
from vector_summary import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
navy='#132b40';blue='#165f98';teal='#006f60';rust='#b04123';gray='#52687a';purple='#694990'
def savefig(fig,name):
    fig.savefig(ROOT/('vector_'+name+'.png'),dpi=130,facecolor='white');plt.close(fig)

def getp(profiles,name,end):
    rs=[r['layers'] for r in profiles if r['name']==name and r['seen']==end]
    assert len(rs)==len(SEEDS)
    arr=np.full((8,10),np.nan);arr[:,0]=0
    for i,items in enumerate(zip(*rs)):
        total=sum(c[0] for c in items)
        arr[i,0]=total
        if total>=10:arr[i,1:]=sum(c[0]*np.array(c[1:]) for c in items if c[0])/total
    return arr

def panel(ax,x,labels,head,col,style):
    cm=LinearSegmentedColormap.from_list('custom',['#eff4f7',col])
    scale=np.log10(1+1e6*x) if style=='small' else (np.log1p(x*5) if style=='norm' else x)
    hi=np.nanmax(scale)
    ax.imshow(scale,cmap=cm,aspect='auto',vmin=0,vmax=hi)
    ax.set_xticks(range(8),[str(i+1)+' 段' for i in range(8)])
    ax.set_yticks(range(len(labels)),labels)
    ax.set_title(head,loc='left',fontsize=12,color=navy,pad=8)
    ax.tick_params(length=0,pad=6)
    for s in ax.spines.values():s.set_visible(False)
    for i,j in np.ndindex(x.shape):
        f=x[i,j]
        label='—' if np.isnan(f) else ('0' if not f else (f'{f:.1f}' if style=='pct' else (f'{f:.1e}' if f<.001 else f'{f:.3g}')))
        ax.text(j,i,label,ha='center',va='center',fontsize=9.5,color='white' if scale[i,j]>.64*hi else navy)

def layer():
    p=read('layers')
    names=['pure16v','blend16v','full16v','wideStep16v','soft16v','gentle16v']
    labs=['纯 J','固定 ¼','小步全程','大步停算','软门停算','小步停算']
    a=np.stack([getp(p,n,4096) for n in names])
    fig,axes=plt.subplots(5,1,figsize=(11.4,15))
    fig.subplots_adjust(left=.137,right=.975,top=.904,bottom=.064,hspace=.56)
    fig.text(.027,.958,'两条向量怎样接管下一段权重？',fontsize=19,weight='bold',color=navy)
    fig.text(.027,.928,'宽度 16    /    训练 4,096 张后    /    5 个种子 × 48 张固定验证图    /    每列是实际执行的一段',color=gray)
    for ax,(j,title,col,style) in zip(axes,[(1,'①  共享权重 W 的行系数  |u|  均值   ·   对数色阶',blue,'small'),(2,'②  恒等映射的系数  |v|  均值',teal,'linear'),(5,'③  从入口至该段的累计雅可比稳定秩',purple,'linear'),(3,'④  隐藏向量长度    →    前向',blue,'norm'),(4,'⑤  预激活梯度长度    ←    反向',rust,'norm')]):
        panel(ax,a[:,:,j],labs,title,col,style)
    fig.text(.03,.015,'横线表示到达该段的探针不足 10 个。各图独立色阶，向量与梯度长度用对数映射。单元格数字为原始均值。\n稳定秩按每张图计算再平均，零变换记为 0。u 变小不代表之前各段对当前状态的影响消失。',color=gray,fontsize=10)
    savefig(fig,'layers')
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    fig.subplots_adjust(left=.09,right=.965,top=.84,bottom=.12,hspace=.42,wspace=.22)
    fig.text(.04,.93,'从第 1 张开始，哪些方向能传到最后？',color=navy,fontsize=17,weight='bold')
    for ax,n,desc in zip(axes.flat,['pure16v','blend16v','full16v','blend64v'],['纯 J · 16 维','固定 ¼ · 16 维','小步全程 · 16 维','固定 ¼ · 64 维']):
        for step,col,m in [(1,'#8294a3','o'),(256,blue,'s'),(4096,rust,'D')]:
            vals=getp(p,n,step)[:,5]
            ax.plot(range(1,9),vals,marker=m,lw=1.8,ms=4,color=col,label=f'{step:,} 张')
        ax.set_title(desc,fontsize=12,loc='left',color=navy)
        ax.set_xticks(range(1,9));ax.set_ylim(0,6 if n!='blend64v' else max(18,ax.get_ylim()[1]))
        ax.grid(axis='y',alpha=.2);ax.set_xlabel('递推段');ax.set_ylabel('累计稳定秩')
    fig.legend(*axes[0,0].get_legend_handles_labels(),frameon=False,ncol=3,loc='upper right',bbox_to_anchor=(.975,.965))
    savefig(fig,'early')

def speed():
    g=groups(SEEDS)
    fig,axes=plt.subplots(1,3,figsize=(12,5.5))
    fig.subplots_adjust(left=.125,right=.98,top=.74,bottom=.19,wspace=.17)
    fig.text(.025,.91,'同一个算子改成双向量后，快了多少？',fontsize=18,weight='bold',color=navy)
    fig.text(.025,.835,'显式矩阵时间 ÷ 双向量时间    /    每个点代表一个种子    /    菱形为中位数    /    右侧更快',color=gray)
    nd=[s+str(d) for s in ['blend','gentle','three'] for d in (16,32,64)]
    labs=[s+str(d) for s in ['固定 8 段 · ','自适应 · ','固定 3 段 · '] for d in (16,32,64)]
    for j,(ax,key,title,col) in enumerate(zip(axes,['train','test_us','calls'],['训练整条流','连续逐张推理','独立单张调用'],[teal,blue,purple])):
        data=[ratio(g[n+'m'],g[n+'v'],key) for n in nd]
        ax.axvline(1,ls=':',color=gray,lw=1.3)
        for i,vals in enumerate(data):
            mid=median(vals)
            ax.plot([min(vals),max(vals)],[i,i],lw=1.3,color=col,alpha=.5)
            ax.scatter(vals,[i]*len(vals),s=14,color=col,alpha=.43)
            ax.scatter([mid],[i],s=36,marker='D',color=col)
            ax.text(max(vals)+.04,i,f'{mid:.2f}×',va='center',fontsize=9.5,color=navy)
        ax.set_xlim(min(.5,min(map(min,data))-.02),max(map(max,data))*1.27)
        ax.set_yticks(range(len(nd)),labs if j==0 else ['']*len(nd));ax.invert_yaxis()
        for y in (2.5,5.5):ax.axhline(y,lw=.8,color='#dbe2e6')
        ax.set_title(title,loc='left',color=navy,fontsize=12);ax.tick_params(axis='y',length=0)
        ax.set_xlabel('速度比（倍）')
    fig.text(.03,.035,'同一轮、同一宽度、同一停止规则配对。基准是显式矩阵递推，普通网络对照另见明细。',fontsize=10,color=gray)
    savefig(fig,'speed')
if __name__=='__main__':layer();speed()
def intervention():
    results=read('intervention')
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.9))
    fig.subplots_adjust(top=.75,left=.09,right=.98,bottom=.21,wspace=.24)
    fig.text(.025,.91,'只关掉一条向量，多少预测会改变？',fontsize=18,weight='bold',color=navy)
    fig.text(.025,.825,'训练后冻结参数    /    横轴指定从哪一段起持续关掉该项    /    每组 5 × 10,000 次测试',color=gray)
    for ax,which,col,title in zip(axes,['u','v'],[blue,rust],['去掉 u · 不再做共享矩阵乘法','去掉 v · 取消恒等传递']):
        for n,marker,color,lab in [('full16v','o',col,'小步全程 16 维'),('blend64v','s',teal,'固定 ¼ 64 维')]:
            y=[sum(r['flips'] for r in results if r['remove']==which and r['cut']==i and r['name']==n) for i in range(2,9)]
            ax.plot(range(2,9),np.array(y)+1,color=color,marker=marker,label=lab)
            for j,v in enumerate(y):
                ax.annotate(f'{v:,}',(j+2,v+1),xytext=(0,9 if ((n=='blend64v')==(which=='u')) else -14),textcoords='offset points',ha='center',fontsize=9,color=color)
        ax.set_title(title,color=navy,fontsize=12,loc='left',pad=9)
        ax.set_xlim(1.55,8.45);ax.set_xticks(range(2,9));ax.set_xlabel('开始干预的段')
        ax.set_yscale('log');ax.set_ylim(.19,400000);ax.set_yticks([1,11,101,1001,10001,50001],['0','10','100','1,000','10,000','50,000'])
        ax.grid(axis='y',alpha=.18);ax.set_ylabel('预测变化次数')
        ax.legend(loc='lower left' if which=='v' else 'upper right',fontsize=9,frameon=False)
    fig.text(.025,.035,'纵轴按 log(1 + 次数) 显示。翻转包括改对、改错和错换成另一种错。零次翻转不等于数值完全相同。',color=gray,fontsize=10)
    savefig(fig,'intervention')
if __name__=='__main__' and (OUT/'intervention.json').exists():intervention()
