from study_models import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
    plt.rcParams.update({'font.size':14,'axes.labelsize':14,'axes.titlesize':15,'xtick.labelsize':14,'ytick.labelsize':14,'legend.fontsize':14})
    directory=ROOT/'figures';directory.mkdir(exist_ok=True)
    d=pd.read_csv(ROOT/'results/P1_summary.csv')
    d=d[(d.protocol=='study')&d.dataset.isin(['BCCD','AAC','RAC'])]
    order=['kNN','QP','RF','clusterRF','HGB']
    fig,axes=plt.subplots(1,3,figsize=(10,3.6))
    for ax,name in zip(axes,['BCCD','AAC','RAC']):
        z=d[d.dataset==name].set_index('family').loc[order]
        ax.errorbar(z.mse_gain,np.arange(5),xerr=[z.mse_gain-z.simultaneous_low,z.simultaneous_high-z.mse_gain],fmt='o',capsize=3,color='#225b82')
        ax.axvline(0,color='gray',lw=1);ax.set_yticks(range(5),order)
        ax.set_title(name);ax.set_xlabel('MSE gain (MPa²)');ax.invert_yaxis()
    fig.tight_layout();fig.savefig(directory/'P1_gains.png',dpi=220);fig.savefig(directory/'P1_gains.pdf');fig.savefig(directory/'P1_paired_gains.png',dpi=220);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10,3.6))
    for ax,name in zip(axes,['BCCD','AAC','RAC']):
        z=d[d.dataset==name].set_index('family').loc[order]
        ax.plot(range(5),z.baseline_RMSE,'o-',label='Ordinary comparator',color='#777777')
        ax.plot(range(5),z.selected_RMSE,'s-',label='Study-aware',color='#225b82')
        ax.set_xticks(range(5),order,rotation=40);ax.set_ylabel('RMSE (MPa)');ax.set_title(name)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,fontsize=14)
    fig.tight_layout(rect=(0,0,1,.85));fig.savefig(directory/'P1_absolute.png',dpi=220);fig.savefig(directory/'P1_absolute.pdf');plt.close(fig)
    z=pd.read_csv(ROOT/'results/P1_mechanism.csv');z=z[(z.protocol=='study')&z.dataset.isin(['BCCD','AAC','RAC'])]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    labels=[f'{r.dataset} {r.family}' for _,r in z.iterrows()]
    for ax,col,title in zip(axes,['delta_q','delta_distance'],['Concentration and loss','Distance and loss']):
        colors={'AAC':'#1f77b4','BCCD':'#ff7f0e','RAC':'#2ca02c'}
        for name,p in z.groupby('dataset'):
            for j,(_,row) in enumerate(p.iterrows()):
                ax.scatter(row[col],row.mse_gain,s=65,color=colors[name],marker='o' if row.family=='kNN' else 's',label=name if j==0 else None)
        ax.axvline(0,color='gray',lw=1);ax.axhline(0,color='gray',lw=1);ax.set_title(title)
        ax.set_xlabel('Change in source concentration q' if col=='delta_q' else 'Change in weighted distance')
        ax.set_ylabel('MSE gain (MPa²)')
    axes[0].legend(loc='center right')
    for marker,label in [('o','kNN'),('s','QP')]:axes[1].scatter([],[],marker=marker,color='black',label=label)
    axes[1].legend(loc='upper right');fig.tight_layout();fig.savefig(directory/'P1_mechanism.png',dpi=220);fig.savefig(directory/'P1_mechanism.pdf');plt.close(fig)
    print('Three P1 figures generated')
if __name__=='__main__':main()
