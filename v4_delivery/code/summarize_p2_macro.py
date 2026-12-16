from study_models import *
def main():
    rows=[]
    for family in ['knn','RF','HGB']:
        path=ROOT/'results'/f'P2_{family}_summary.csv'
        if not path.exists():continue
        d=pd.read_csv(path)
        for (mode,model),group in d[d.target.isin(['AAC','RAC'])].groupby(['mode','meta_model']):
            assert set(group.target)=={'AAC','RAC'}
            error=group.relative_error.mean();naive=group.naive_relative_error.mean()
            rows.append(dict(family=family,mode=mode,meta_model=model,
                             external_macro_relative_error=error,external_macro_naive_error=naive,
                             numeric_pass=error<=.2 and error<=naive/2,
                             confirmatory_pass=False,reason='Unresolved source provenance'))
    pd.DataFrame(rows).to_csv(ROOT/'results/P2_external_macro_summary.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
