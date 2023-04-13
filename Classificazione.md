# Analisi Variabile Target

Vedremo :
* Missing variabile target
* Distribuzione variabile target

**Missing**
Se hai dei Missing nella variabile target, solitamente si escudono i record, comunque capire sempre il motivo di questi missing.
```
def missing(complete_2019_distinct_df):
    df = complete_2019_distinct_df.select("*", F.expr("CASE WHEN label is null THEN '999' ELSE label END as label_"))
    df = df.groupby('label_').agg(F.count('*').alias('n'))
    coun = complete_2019_distinct_df.count()
    print(coun)
    df = df.withColumn('%', (F.col('n')/F.lit(coun))*100)
    return df
```
![image](https://user-images.githubusercontent.com/18244055/231675112-d1f78ce2-d46e-485b-86b9-def121fd68df.png)
 
Posso anche utilizzare Pandas
```
def missing_1(complete_2019_distinct_df):
    df = complete_2019_distinct_df.toPandas()

    def summary(x):
        result ={
            'n' : x['label'].count()
        }
        return pd.Series(result).round(0)

    ff = df.groupby(['label']).apply(summary)
    ff["%"] = ff.apply(lambda x:  100*x / x.sum())
    ff = ff.reset_index()
    return spark.createDataFrame(ff)
```
![image](https://user-images.githubusercontent.com/18244055/231675132-bf5463a4-b2eb-45c6-86df-eed9cbc01bb0.png)

Che da lo stesso risultato di prima. Comunque non ci sono missing

**Distribuzione variabile target**
```
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

def plt_target(complete_2019_distinct_df):

    df = complete_2019_distinct_df.select('label').toPandas()
    ncount = len(df)
    plt.figure(figsize=(12,8))
    ax = sns.countplot(x="label", data=df,order=[0,1],palette=('steelblue', 'darkred'))
    plt.title('Distribution of label')
    ax2=ax.twinx()
    ax2.yaxis.tick_left()
    ax.yaxis.tick_right()
    # Also switch the labels over
    ax.yaxis.set_label_position('right')
    ax2.yaxis.set_label_position('left')
    ax2.set_ylabel('Frequency [%]')

    for p in ax.patches:
        x=p.get_bbox().get_points()[:,0]
        y=p.get_bbox().get_points()[1,1]
        ax.annotate('{:.1f}%'.format(100.*y/ncount), (x.mean(), y), 
                ha='center', va='bottom') 

    ax2.yaxis.set_major_locator(ticker.MultipleLocator(10))
    ax2.grid(None)
    plt.show()
    return None
```
![image](https://user-images.githubusercontent.com/18244055/231675275-d0225e40-6d20-47cb-b1b2-c7facea6b0d9.png)

Come vedi è molto squilibrata la variabie target.Capiamo in seguito se utilizzare un metodo di oversampling o undersampling per ridurre la squilibratura della variabile target.Oppure meglio usare i paramtri nel modello lightGBM che pesano in maniera diversa .
Il bilanciamento aiuta a migliorare **Precision** e **Recall** per le classi meno rappresentate.

