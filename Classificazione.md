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


# Analisi Variabile Categoriche

Vedremo:
* Quante variabili categoriche ho nel dataset
* Distribuzione variabile categorica
* Missing e imput missing
* Eliminazione variabili categoriche con una sola modalità
* Relazione con variabile Target

**Quante variabili categoriche ho nel dataset**

Mi creo un dataframes spark dove ho le colonne categoriche:
```
import pandas as pd
def categoriche(complete_2019_distinct_df):
    variabili_categoriche =[nome for nome, tipo in complete_2019_distinct_df.dtypes if tipo =='string']
    tab_categoriche ={
        'variabili_categoriche' : variabili_categoriche
    }

    return spark.createDataFrame(pd.DataFrame(tab_categoriche))
```
 
![image](https://user-images.githubusercontent.com/18244055/231676108-aeeef9c4-55bc-4658-8492-91078cc97683.png)


In Pandas 
```
column_string = [ col  for col, dt in df.dtypes.items() if dt == object]
```
**Distribuzione variabile categorica**
Il primo grafico è quello di vedere l’histogramma delle variabili categoriche. Ho la varaibile categorica occupazione.La prima cosa mi calcolo una nuova colonna in cui metto a ‘Nulli’ i valori null:
```
.select("*", F.expr("CASE WHEN occupazione is null THEN 'Nulli' ELSE occupazione END as occupazione_"))
```
Adesso plotto la variabile:
```
import seaborn as sns
import matplotlib.pyplot as plt

def distribuzione_cat(complete_2019_distinct_df):
    df = complete_2019_distinct_df\
        .select("*", F.expr("CASE WHEN occupazione is null THEN 'Nulli' ELSE occupazione END as occupazione_"))
    bar,ax = plt.subplots(figsize=(40,20))# il primo 40 è ampiezza il secondo altezza,mi viene un grafico più largo che alto se metto 20,40 mi viene stretto e lungo
    df = df.select('occupazione_').toPandas()
    carrier_count = df['occupazione_'].value_counts()
    sns.set(style="darkgrid")
    ax = sns.barplot(carrier_count.index, carrier_count.values, alpha=0.9)
    plt.title('Frequency Distribution of Occupazione')
    plt.ylabel('Number of Occurrences', fontsize=7)
    #plt.yticks(rotation=45)#rotazione dei valori dell'asse delle y
    plt.xticks(rotation = 90,fontsize=20)#rotazione dei valori dell'asse delle x e ridimensionamento dei nomi,puoi mttere 45 obbliquo ma quando hai molti valori meglio 90
    plt.xlabel('Occupazione', fontsize=10)
    plt.tight_layout()
    plt.show()
```
Avendo messo 40 il grafico mi viene largo è meglio quando hai tante categorie
```
bar,ax = plt.subplots(figsize=(40,20))
```
![image](https://user-images.githubusercontent.com/18244055/231676362-48fdf503-9600-42e5-be89-e77d51a51799.png)
 
Quando hai molti valori forse meglio avere un grafico che su asse delle y ha le categorie:
```
import seaborn as sns
import matplotlib.pyplot as plt

def distribuzione_cat_1(complete_2019_distinct_df):
    df = complete_2019_distinct_df\
        .select("*", F.expr("CASE WHEN occupazione is null THEN 'Nulli' ELSE occupazione END as occupazione_"))

    df = df.select('occupazione_').toPandas()
    bar,ax = plt.subplots(figsize=(20,20))# il primo 20 è ampiezza il secondo altezza,mi viene un grafico quadrato altrimenti se metti 20,40 mi viene stretto e lungo
    ax = sns.countplot(y="occupazione_", data=df)
    plt.title('Distribution of  occupazione')
    plt.xlabel('Number of count occupazione')
    plt.yticks(fontsize =15)
    plt.tight_layout()
    plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231676443-0cb9d2b0-edfc-497b-a0e9-31946b24de5c.png)
 
Altro grafico mettere la percentuale sul totale
```
import seaborn as sns
import matplotlib.pyplot as plt

def distr_cat_perc(complete_2019_distinct_df):
    df = complete_2019_distinct_df\
        .select("*", F.expr("CASE WHEN occupazione is null THEN 'Nulli' ELSE occupazione END as occupazione_"))
    df = df.select('occupazione_').toPandas()
    bar,ax = plt.subplots(figsize=(20,20))# il primo 20 è ampiezza il secondo altezza,mi viene un grafico quadrato altrimenti se metti 20,40 mi viene stretto e lungo
    ax = sns.countplot(y="occupazione_", data=df)
    plt.title('Distribution of  occupazione')
    plt.xlabel('Number of count occupazione')
    total = len(df['occupazione_'])
    for p in ax.patches:
            percentage = '{:.1f}%'.format(100 * p.get_width()/total)
            x = p.get_x() + p.get_width() + 0.02
            y = p.get_y() + p.get_height()/2
            ax.annotate(percentage, (x, y))    
    #plt.xticks(rotation =50,fontsize =18)
    plt.yticks(fontsize =15)
    plt.tight_layout()
    plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231676512-85387755-c93a-48a2-be69-4f495a9391e6.png)

 
Come vedi su asse delle x hai i valori e affianco i grafici e le percentuali, gli impiegati sono il 25,5.Questo è il grafico migliore per valutare una variabile categorica.

**Missing e imput missing**
Come nell’esempio precedente se hai un valore cosi basso di missing, creati una categoria Nulli. E’ la tecnica migliore.
Poresti voler sostituire i missing con il valore modale:

Vediamo due modi ,questo è quello più facile
**Primo metodo**
```
def missing(per_analaisi_categoriche):

    df = per_analaisi_categoriche
    columns = df.columns
    for col_name in columns:
        common = (
            df
            .groupBy(col_name).agg(F.count("*").alias('count')).orderBy('count', ascending=False).first()[col_name]
        )
        df = df.withColumn(col_name, F.when(F.isnull(col_name), common).otherwise(df[col_name]))

    return df
```

**Secondo metodo **
Calcolare la moda di più colonne
Inportante per funzionare il for devi farlo per più variabili per una sola lo vedi dopo:
```
columns = ['professione_','SOCIODEMOGRAFICA_residential_postal_address_province_code']
lls =[df.groupby(i).count().orderBy("count", ascending=False).drop('count').first().asDict() for i in columns]
```
l’output è una lista di dizionari :
```
[{'professione_': 'DIPENDENTE AZ. INDUSTRIALE'}, {'SOCIODEMOGRAFICA_residential_postal_address_province_code': 'RM'}]
```
Per avere un dizionare da mettere dopo nel fillna
```
ast ={}
[ast.update(k) for k in lls]
```

Ast adesso è un dizionario che posso mettere in fillna
```
{'professione_': 'DIPENDENTE AZ. INDUSTRIALE', 'SOCIODEMOGRAFICA_residential_postal_address_province_code': 'RM'}
```
Adesso riempio i nulli:
```
df = df.fillna(ast)
```
**Calcolare la moda per una sola colonna**
```
columns='professione_'
lls =df.groupby(columns).count().orderBy("count",ascending=False).drop('count').first().asDict()

{'professione_': 'DIPENDENTE AZ. INDUSTRIALE'}
```

Adesso lo posso mettere in fillna

```
df = df.fillna(lls)
```

*Eliminazione variabili categoriche con una sola modalità*
Se una variabile categorica contiene solo una modalità la si può eliminare
```
# per le categoriche se hanno un valore univoco
colonne_categoriche =  df.select_dtypes([bool, object]).columns
categoriche_costanti = df[colonne_categoriche].nunique()[lambda x : x<2].index.tolist()
print(f'variabili categoriche univoche = {categoriche_costanti}')
```

mi restituisce una lista di eventuali variabili con una sola modalità

**Relazione con variabile Target**
Esempio nel modello CQS ,una variabile molto importante è la professione, ho fatto un grafico della variabile professione vs label:
Lo vedo Graficamente
```
import matplotlib.pyplot as plt
df = SplitTrainTest.select('cust_prof_activity_cd_desc', 'label')
tr =df.toPandas().groupby(['cust_prof_activity_cd_desc','label']).cust_prof_activity_cd_desc.count().unstack()
percentuale_riga = tr.div(tr.sum(1), axis=0)
colors_list = ['#5cb85c','#5bc0de'] # nel caso ho una multiclasse con tre o quattro valori devi aggiungere qui altri tre o quattro valori
# Change this line to plot percentages instead of absolute values
ax = (percentuale_riga).plot(kind='bar',figsize=(15,4),width = 0.8,color = colors_list,edgecolor=None)
#plt.legend(labels=percentuale_riga.columns,fontsize= 6)
plt.title("Percentage Profession in label",fontsize= 14)

plt.xticks(fontsize=10,rotation='horizontal') # se non metti horizontal i nomi dell' asse delle x vengono verticali
for spine in plt.gca().spines.values():
    spine.set_visible(False)
plt.yticks([])

# Add this loop to add the annotations
for p in ax.patches:
    width, height = p.get_width(), p.get_height()
    x, y = p.get_xy() 
    ax.annotate('{:.0%}'.format(height), (x, y + height + 0.01))
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231677428-7dde2a16-29c9-4c83-95ba-0b4391654c11.png)

 
Come vedi hai alcune categorie che hanno una incidenza maggiore deggli 1.

Una cosa che ho fatto è stata raggruppare la variabile delle professioni,in tre gruppi sentendo Antonio che alla fine in iniziativa entrano i dipendenti pubblici e Penionati,

```
df =df.withColumn(‘professione’,F.when(F.col(‘cust_prof_activity_cd_desc’).isin([‘DIPENDENTE PUBBLICA AMMIN.’,’DIRIGENTE PUBBLICA AMMIN.’,’DIRIGENTE PUBBLICA AMMIN.’,’DOCENTE UNIVERSITARIO’,’INSEGNANTE’,’MAGISTRATO’,’MILITARE’,’PARAMEDICO’,’UFFICIALE’,’INSEGNANTE ATT.RICREATIVE’,’UFFICIALE’]),’DIPENDENTE PUBBLICO’).otherwise(F.when(F.col(‘cust_prof_activity_cd_desc’)== ‘PENSIONATO’,’PENSIONATO’).otherwise(‘ALTRE ATTIVITA’))).toPandas()
tr =df.groupby([‘professione’,’label’]).professione.count().unstack()
percentuale_riga = tr.div(tr.sum(1), axis=0)
colors_list = [‘#5cb85c’,’#5bc0de’] # nel caso ho una multiclasse con tre o quattro valori devi aggiungere qui altri tre o quattro valori
# Change this line to plot percentages instead of absolute values
ax = (percentuale_riga).plot(kind=’bar’,figsize=(15,4),width = 0.8,color = colors_list,edgecolor=None)
#plt.legend(labels=percentuale_riga.columns,fontsize= 6)
plt.title(“Percentage Profession in label”,fontsize= 14)

plt.xticks(fontsize=10,rotation=’horizontal’) # se non metti horizontal i nomi dell’ asse delle x vengono verticali
for spine in plt.gca().spines.values():
    spine.set_visible(False)
plt.yticks([])

# Add this loop to add the annotations
for p in ax.patches:
    width, height = p.get_width(), p.get_height()
    x, y = p.get_xy() 
    ax.annotate(‘{:.0%}’.format(height), (x, y + height + 0.01))
plt.show()
```

![image](https://user-images.githubusercontent.com/18244055/231677547-a8f7e657-2444-409f-83d5-288784bdd39a.png)

Come vedi Dipendenti pubblici e Pensionati hanno una maggiore % di clienti che hanno fatto CQS.

__Ho lanciato due modelli uno con la variabile non raggruppata e uno con lavariabile raggruppata:

![image](https://user-images.githubusercontent.com/18244055/231677621-c783e95e-a1c9-4a13-8239-b34841435ae2.png) 
![image](https://user-images.githubusercontent.com/18244055/231677656-300e98e4-3049-4104-a45e-32fcfbf50705.png)


Come vedi in entrambi i casi la professione e cust_prof_activity_cd_desc sono al secondo posto ,è solo di pocchissimo diminuto AUC nel modello con la raggruppazione della professione.
Un altro grafico per rappresentare la variabile target vs la label è :
```
import seaborn as sns
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as mpatches
def unnamed_1(complete_2019_distinct_df):
    df = complete_2019_distinct_df\
        .select('customer_key',"label", F.expr("CASE WHEN titolo_studio is null THEN 'Nulli' ELSE titolo_studio END as titolo_studio_")).toPandas()
    # Transpose so survived + did not survive add up to 1, divide by the total number (transposed), then transpose one more time for plotting
    counts_df = df.groupby(["titolo_studio_", "label"])["customer_key"].count().unstack()
    survived_percents_df = counts_df.T.div(counts_df.T.sum()).T
    fig, ax = plt.subplots()
    ax.set_xlabel("titolo di studio")
    # ax.set_xticklabels([1, 2, 3], rotation=0)
    survived_percents_df.plot(kind="bar", stacked=True, color=["green", "blue"], ax=ax)
    ax.set_ylabel("Proportion")
    color_patches = [
        mpatches.Patch(facecolor="blue", label="1 label"),
        mpatches.Patch(facecolor="green", label="0 label")
    ]
    ax.legend(handles=color_patches)

    fig.suptitle("titolo_di_studio vs. Label")
    plt.tight_layout()
    plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231677727-a7fb12bf-0433-40a2-81c6-20235b893d56.png)

Adesso vedo un grafico che ho preso da  Interpretable machine learning with python
```
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt 
import matplotlib.ticker as plticker

def unnamed_1_1_1(complete_2019_distinct_df):
    df = complete_2019_distinct_df\
        .select("label","customer_key", F.expr("CASE WHEN occupazione is null THEN 'Nulli' ELSE occupazione END as occupazione_")).toPandas()
    # Transpose so survived + did not survive add up to 1, divide by the total number (transposed), then transpose one more time for plotting
    plot_prob_progression(df.occupazione_, df.label ,use_quartiles=True, xlabel='Occupazione',title='Probability of Default by Occupazione', mean_line=True)
    plt.tight_layout()
    plt.show()
    return None
```
![image](https://user-images.githubusercontent.com/18244055/231678047-0e50c913-8381-47cb-a70b-4337dd080572.png)

Questo ti dice esempio che Agricolo a T.Determinato ha una probabilità del 8% di fare un prestito.

Ho fatto i due grafici per il titolo di studio:
![image](https://user-images.githubusercontent.com/18244055/231678160-ee6cb526-6133-4dfd-adf0-ee7e82fa3901.png)
 
È la sintesi dei due grafici:
![image](https://user-images.githubusercontent.com/18244055/231678207-3e81c33d-3699-4d22-a1bd-c7de6ee39468.png)
![image](https://user-images.githubusercontent.com/18244055/231678244-546305af-53c6-4404-9bb2-a5417ee3f0c9.png)
 
I diplomati sono il 48% sia nella parte sotto del primo grafico che su quest’ultimo.Il primo ed il secondo dicono la stessa cosa il secondo non considera i decimali ma se vedi N:A per entrambi ha 8%.
Ecco la funzione
```
def plot_prob_progression(x, y, x_intervals=7, use_quartiles=False,\
                          xlabel=None, ylabel=None, title=None, model=None, X_df=None, x_col=None,\
                         mean_line=False, figsize=(12,6), x_margin=0.01):
    if isinstance(x, list): x = np.array(x)
    if isinstance(y, list): y = np.array(y)
    if (not isinstance(x, (str, pd.core.series.Series, np.ndarray))) or (not isinstance(y, (str, pd.core.series.Series, np.ndarray))):
        raise Exception("x and y must be either lists, pandas series or numpy arrays. x can be string when dataset is provided seperately")
    if (isinstance(x, (pd.core.series.Series, np.ndarray)) and (len(x.shape) != 1)) or ((isinstance(y, (pd.core.series.Series, np.ndarray))) and (len(y.shape) != 1)):
        raise Exception("x and y must have a single dimension")
    if (isinstance(x_intervals, (int)) and (x_intervals < 2)) or (isinstance(x_intervals, (list, np.ndarray)) and (len(x_intervals) < 2)):
        raise Exception("there must be at least two intervals to plot")
    if not np.isin(y.dtype, [int, float, 'int8', 'int16', 'int32', 'float16', 'float32']):
        raise Exception("y dimension must be a list, pandas series or numpy array of integers or floats")
    if max(y) == min(y):
        raise Exception("y dimension must have at least two values")
    elif len(np.unique(y)) == 2 and ((max(y) != 1) or (min(y) != 0)):
        raise Exception("y dimension if has two values must have a max of exactly 1 and min of exactly zero")
    elif len(np.unique(y)) > 2 and ((max(y) <= 1) or (min(y) >= 0)):
        raise Exception("y dimension if has more than two values must have range between between 0-1")
    x_use_continuous_bins = (model is not None) and (isinstance(x_intervals, (list, np.ndarray)))
    x, x_bins = discretize(x, x_intervals, use_quartiles, x_use_continuous_bins)
    x_range = [*range(len(x_bins))]
    plot_df = pd.DataFrame({'x':x_range})
    if (model is not None) and (X_df is not None) and (x_col is not None):
        preds = model.predict(X_df).squeeze()
        if len(np.unique(preds)) <= 2:
            preds = model.predict_proba(X_df)[:,1]
        x_, _ = discretize(X_df[x_col], x_intervals, use_quartiles, x_use_continuous_bins)
        xy_df = pd.DataFrame({'x':x_, 'y':preds})
    else:
        xy_df = pd.DataFrame({'x':x,'y':y})
    probs_df = xy_df.groupby(['x']).mean().reset_index()
    probs_df = pd.merge(plot_df, probs_df, how='left', on='x').fillna(0)
    
    sns.set()
    x_bin_cnt = len(x_bins)
    l_width = 0.933
    r_width = 0.05
    w, h = figsize
    wp = (w-l_width-r_width)/9.27356902357
    xh_margin = ((wp-(x_margin*2))/(x_bin_cnt*2))+x_margin
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=figsize,\
                                   gridspec_kw={'height_ratios': [3, 1]})
    if title is not None:
        fig.suptitle(title, fontsize=21)
        plt.subplots_adjust(top = 0.92, bottom=0.01, hspace=0.001, wspace=0.001)
    else:
        plt.subplots_adjust(top = 0.99, bottom=0.01, hspace=0.001, wspace=0.001)
    ax0.minorticks_on()
    sns.lineplot(data=probs_df, x='x', y='y', ax=ax0)
    ax0.set_ylabel('Probability', fontsize=10)
    ax0.set_xlabel('')
    ax0.grid(b=True, axis='x', which='minor', color='w', linestyle=':')
    #ax0.set_xticks([], [])
    ax0.margins(x=xh_margin)
    if mean_line:
        ax0.axhline(y=xy_df.y.mean(), c='red', linestyle='dashed', label="mean")
        ax0.legend()
    sns.histplot(xy_df, x="x", stat='probability', bins=np.arange(x_bin_cnt+1)-0.5, ax=ax1)
    ax1.set_ylabel('Observations', fontsize=10)
    ax1.set_xticklabels(xlabel, rotation = 45, ha="right",fontsize=7)
    ax1.set_xlabel(xlabel, fontsize=10)
    ax1.xaxis.set_major_locator(plticker.MultipleLocator(base=1.0))
    ax1.set_xticklabels(['']+list(x_bins))
    ax1.margins(x=x_margin)
    plt.show()

def discretize(v, v_intervals, use_quartiles=False, use_continuous_bins=False):
    if isinstance(v, (pd.core.series.Series, np.ndarray)) and isinstance(v_intervals, (list, np.ndarray)) and len(np.unique(v)) != len(v_intervals):
        raise Exception("length of interval must match unique items in array")
        
    if isinstance(v, (str)) and isinstance(v_intervals, (list, np.ndarray)):
        #name of variable instead of array and list of intervals used
        if isinstance(v_intervals, list): v_intervals = np.array(v_intervals)
        return v, v_intervals
    
    if (np.isin(v.dtype, [int, float, 'int8', 'int16', 'int32', 'float16', 'float32'])) and (isinstance(v_intervals, (int))) and (len(np.unique(v)) >= v_intervals) and (max(v) > min(v)):
        #v is discretizable, otherwise assumed to be already discretized
        if use_continuous_bins:
            if use_quartiles:
                v, bins = pd.qcut(v, v_intervals, duplicates='drop', retbins=True, labels=True, precision=2)
            else:
                v, bins = pd.cut(v, v_intervals, duplicates='drop', retbins=True, labels=True, precision=2)
        else:
            if use_quartiles:
                v = pd.qcut(v, v_intervals, duplicates='drop', precision=2)
            else:
                v = pd.cut(v, v_intervals, duplicates='drop', precision=2)
        
    if np.isin(v.dtype, [object, 'category']):
        if not isinstance(v, (pd.core.series.Series)):
            v = pd.Series(v)
        bins = np.sort(np.unique(v)).astype(str)
        v = v.astype(str)
        bin_dict = {bins[i]:i for i in range(len(bins))} 
        v = v.replace(bin_dict)
    else:
        bins = np.unique(v)
        
    if isinstance(v_intervals, (list, np.ndarray)) and len(bins) == len(v_intervals):
        bins = v_intervals
                       
    return v, bins
```

**Vediamo altri grafici**
Gender vs target
Usando il blocco di codice sottostante, possiamo facilmente visualizzare l'aspetto di Churn Rate (1-Retention Rate) per ogni valore:
```
df_plot = df_data.groupby('gender').Churn.mean().reset_index()
plot_data = [
    go.Bar(
        x=df_plot['gender'],
        y=df_plot['Churn'],
        width = [0.5, 0.5],
        marker=dict(
        color=['green', 'blue'])
    )
]
plot_layout = go.Layout(
        xaxis={"type": "category"},
        yaxis={"title": "Churn Rate"},
        title='Gender',
        plot_bgcolor  = 'rgb(243,243,243)',
        paper_bgcolor  = 'rgb(243,243,243)',
    )
fig = go.Figure(data=plot_data, layout=plot_layout)
pyoff.iplot(fig)
```
![image](https://user-images.githubusercontent.com/18244055/231678373-4f8349fe-4a2c-4022-8e20-53aeb2e60b8d.png)
 
Ripartizione per genere per il tasso di churn rate:
 
![image](https://user-images.githubusercontent.com/18244055/231678397-fb07eca9-1719-47ea-8b18-2321099fd046.png)

 
I clienti di sesso femminile hanno maggiori probabilità di churn rispetto ai clienti di sesso maschile, ma la differenza è minima (~0,8%).

# Analisi Variabili Numeriche

In questa parte vedremo:
* Analisi preliminare di tutte le variabili continue
* Missing e imput missing
* Eliminazione Variabili con poca varianza e duplicate
* Outliers 
* Standardizzazione delle variabili
* Relazione con variabile Target
* Relazione due variabili continue e variabile Target
* Da quale variabile partire per analisi

**Analisi preliminare tutte le variabili continue**
Prima di iniziare analisi sulle variabili continue mi faccio delle analisi su tutte le variabili continue:Distribuzione dei missing delle variabili continue.
* Grafico distribuzione di tutte le variabili continue 

Distribuzione dei missing delle variabili continue
Vediamo la percentuale di missing nelle variabili continue:
```
def distribution_m(per_analaisi_categoriche):
    #escludo le variabili categoriche ,faccio una valutazione a parte per loro
    non_string_cols = [nome for nome, tipo in per_analaisi_categoriche.dtypes if tipo !='string']
    result = per_analaisi_categoriche.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in non_string_cols if c not in('target','ndg')]).toPandas().T.reset_index()
    result.columns = ['Variabili', 'count']
    countNull =spark.createDataFrame(result)
    #Elimino le variabili che hanno zero come numero di missing
    countNull = countNull.filter(F.col('count') > 0)

    count_ = per_analaisi_categoriche.count() 
    percent  = countNull.withColumn('perc',(F.col('count')/count_)*100)

    return percent
```
![image](https://user-images.githubusercontent.com/18244055/231709112-ace0df6d-68f5-4cbe-b7c9-747a5dfbb7a5.png)

Ci sono variabili che hanno più del 90 percento di missing. Plotto i risultati in un grafico

```
import seaborn as sns
import matplotlib.pyplot as plt
def distribution_m(per_analaisi_categoriche):
    #escludo le variabili categoriche ,faccio una valutazione a parte per loro
    non_string_cols = [nome for nome, tipo in per_analaisi_categoriche.dtypes if tipo !='string']
    result = per_analaisi_categoriche.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in non_string_cols if c not in('target','ndg')]).toPandas().T.reset_index()
    result.columns = ['Variabili', 'count']
    countNull =spark.createDataFrame(result)
    #Elimino le variabili che hanno zero come numero di missing
    countNull = countNull.filter(F.col('count') > 0)

    count_ = per_analaisi_categoriche.count() 
    percent  = countNull.withColumn('perc',(F.col('count')/count_)*100)

    df = percent.select('Variabili','perc').toPandas()
    bar,ax = plt.subplots(figsize=(80,40)) # ho messo 80 perchè le variabili sono 80 con missing >0, 40 è altezza
    ax = sns.barplot(df.Variabili, df.perc)
    ax.axhline(50) #aggiungo una linea orizzontale al 50 percento
    plt.title('Frequency Percenteg of missing')
    plt.ylabel('Number of Occurrences', fontsize=5)
    plt.xticks(rotation = 90,fontsize=30)#rotazione dei valori dell'asse delle x e ridimensionamento dei nomi,puoi mttere 45 obbliquo ma quando hai molti valori meglio 90
    plt.xlabel('Variabili', fontsize=5)
    plt.tight_layout()
    plt.show()
    return percent
```
![image](https://user-images.githubusercontent.com/18244055/231709643-2b01a8d9-96a0-433a-868d-ab72d3bb1293.png)

Ci sono molte variabili che hanno più del 50% di missing,il 50 percento è la linea .

Se voglio lo stesso grafico ma per orizzontale basta invertire :
```
ax = sns.barplot(df.Variabili, df.perc)

#in
ax = sns.barplot(df.perc,df.Variabili)
```
Lo vediamo adesso
```
import seaborn as sns
import matplotlib.pyplot as plt
def distribution_m(per_analaisi_categoriche):
    #escludo le variabili categoriche ,faccio una valutazione a parte per loro
    non_string_cols = [nome for nome, tipo in per_analaisi_categoriche.dtypes if tipo !='string']
    result = per_analaisi_categoriche.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in non_string_cols if c not in('target','ndg')]).toPandas().T.reset_index()
    result.columns = ['Variabili', 'count']
    countNull =spark.createDataFrame(result)
    #Elimino le variabili che hanno zero come numero di missing
    countNull = countNull.filter(F.col('count') > 0)

    count_ = per_analaisi_categoriche.count() 
    percent  = countNull.withColumn('perc',(F.col('count')/count_)*100)

    df = percent.select('Variabili','perc').toPandas()
    ax = plt.figure(figsize=(40,40))
    ax = sns.barplot(df.perc,df.Variabili) # per averlo orizzontale è stato sufficiente invertire la x con la y
    plt.axvline(x=50,color='b', ls='--', lw=2.5, label='50% of missing')# aggiungo linea verticale del 50 percento
    plt.title('Frequency Percenteg of missing')
    plt.ylabel('Number of Occurrences', fontsize=10)
    plt.yticks(fontsize=12)#ho dovuto ridurre dimenzioni dei nomi delle variabili
    plt.xticks(rotation = 90,fontsize=30)#rotazione dei valori dell'asse delle x e ridimensionamento dei nomi,puoi mttere 45 obbliquo ma quando hai molti valori meglio 90
    plt.xlabel('Variabili', fontsize=5)
    plt.tight_layout()
    plt.show()
    return percent
```
![image](https://user-images.githubusercontent.com/18244055/231709845-6853060b-b61f-4600-ac62-9e372683c3d1.png)
 
Ho dovuto un po’ ridurre e aumentare:
```
ax = plt.figure(figsize=(40,40))
```
e 
```
plt.yticks(fontsize=12)#ho dovuto ridurre dimenzioni dei nomi delle variabili
```
per avere un grafico un po’ leggibile


**Grafico distribuzione di tutte le variabili continue**
Faccio la distribuzione delle singole variabili continue,viste che sono tante per adesso faccio un grafico solo con 21 varabili numeriche,posso modificare il grafico
```
import seaborn as sns
import matplotlib.pyplot as plt
def unnamed_2(per_analaisi_categoriche):
    non_string_cols = [nome for nome, tipo in per_analaisi_categoriche.dtypes if tipo !='string' and nome !='target']
    prime_venti_colonne=non_string_cols[0:20] # prendo le prime 36 colonne numeriche

    X = per_analaisi_categoriche.select(*prime_venti_colonne).toPandas()

    sns.set_style('dark')
    fig = plt.figure(figsize = (20,20))
    fig.subplots_adjust(hspace = 0.30, wspace = 0.30)
    k=0
    for i in range(1, len(X.columns) + 1):
        ax = fig.add_subplot(11, 4, i)
        sns.distplot(X[X.columns[k]],color = 'teal')
        k = k + 1
        if k == len(X.columns): break
    plt.tight_layout()
    plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231710048-49115dd0-ddb6-4b2c-9d00-e70971e2f034.png)


Nota :solo poche hanno una distribuzione normale ed in più i grafici sono fatti con i missing ,ancora non ho imputato i missing.Dopo per le variabili non normali fare la trasformazione logaritmica come esempio su Kaggle: https://www.kaggle.com/lasmith/house-price-regression-with-lightgbm


**Missing e imput missing**
Vedo distribuzione missing ed elimino se non importanti le variabili con più del 60% di missing,valuta sempre se sono importanti
* Elimino variabili con più del 60% percento di missing
* Inputo i missing 
* Vedi se non cambi la distribuzione graficamente delle variabili

Elimino variabili con più del 60% percento di missing
Se voglio eliminare le variabili con più del 60 percento di missing:
```
def missing(df):
    threshold = 0.60
    result = df.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns if c not in('label','key')]).toPandas().T.reset_index()
    result.columns = ['Variabili', 'count']
    countNull =spark.createDataFrame(result)

    
    count_ = df.count() 
    percent  = countNull.withColumn('perc',(F.col('count')/count_))
    listdrop = percent.filter(F.col('perc')>threshold).rdd.map(lambda row : row[0]).collect()
    print(listdrop)
    df = df.drop(* listdrop)
    return  df
```
Importante: valuta sempre quali solo le variabili che stai eliminando

**Inputo i missing**
La mediana è spesso una scelta migliore della media. La mediana garantisce che metà dei dati sia superiore al valore dato e metà dei dati sia inferiore. La media, al contrario, è vulnerabile agli outlier.
```
def get_imputer(df):
        from pyspark.ml.feature import Imputer
        float_cols = [col for col,col_type in df.dtypes if col_type in ['double', 'int','float']]
        imputer = Imputer(inputCols=float_cols, \
            outputCols=float_cols).setStrategy("median")
        out_df = imputer.fit(df).transform(df)
        return out_df 

    df = get_imputer(df) 
 ```

Vedi se non cambi la distribuzione graficamente delle variabili
Per vedere se cambia la distribuzione prima e dopo l’imputazione dei missing è meglio crearmi le tabelle imputate con il prefix,modifico la query precedente
```
def get_imputer(df):
    from pyspark.ml.feature import Imputer
    float_cols = [col for col,col_type in df.dtypes if col_type in ('double', 'integer')]
    imputer = Imputer(inputCols=float_cols, \
        outputCols=[f'{f}_imputer' for f in float_cols]).setStrategy("median")
    out_df = imputer.fit(df).transform(df)
    return out_df 

df = get_imputer(df) 
```
Adesso faccio i grafici
Devo prendere le stesse colonne normali e quelle inputate con la mediana
```
import seaborn as sns
import matplotlib.pyplot as plt

def grap(no_trasformation_1_1):
    df = no_trasformation_1_1
    float_cols = [col for col,col_type in df.dtypes if col_type == 'double']
    col_inputer = [i for i in float_cols if '_imputer' in i]
    col = [i for i in float_cols if '_imputer' not in i]
    ll_insieme = []
    for i in col_inputer:
        for j in col:
            if j in i:
               ll_insieme.append(j),ll_insieme.append(i)

    df = no_trasformation_1_1.toPandas()
    sns.set_style('dark')
    fig = plt.figure(figsize = (20,20))
    # vedo solo le prime n colonne 
    n_colonne = 10
    ll_insieme = ll_insieme [:n_colonne ]

    k=0
    for i in range(0,len(ll_insieme)):
        ax = fig.add_subplot(n_colonne, 2, i+1)
        sns.distplot(df[ll_insieme[i]],color = 'teal')
        k = k + 1
        if k == len(ll_insieme): break
    fig.tight_layout()
    plt.tight_layout()
    plt.show()

```
![image](https://user-images.githubusercontent.com/18244055/231713553-625be34a-164d-43f8-98f2-74048008211e.png)
 
Ha destra hai la variabile normale a sinistra quella inputata

**Grafico distribuzione di tutte le variabili continue**
Faccio la distribuzione delle singole variabili continue,viste che sono tante per adesso faccio un grafico solo con 21 varabili numeriche,posso modificare il grafico
```
import seaborn as sns
import matplotlib.pyplot as plt
def unnamed_2(per_analaisi_categoriche):
    non_string_cols = [nome for nome, tipo in per_analaisi_categoriche.dtypes if tipo !='string' and nome !='target']
    prime_venti_colonne=non_string_cols[0:20] # prendo le prime 36 colonne numeriche

    X = per_analaisi_categoriche.select(*prime_venti_colonne).toPandas()

    sns.set_style('dark')
    fig = plt.figure(figsize = (20,20))
    fig.subplots_adjust(hspace = 0.30, wspace = 0.30)
    k=0
    for i in range(1, len(X.columns) + 1):
        ax = fig.add_subplot(11, 4, i)
        sns.distplot(X[X.columns[k]],color = 'teal')
        k = k + 1
        if k == len(X.columns): break
    plt.tight_layout()
    plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231714139-2adfb5ba-da21-45de-afc1-856374d72700.png)

 
Nota :solo poche hanno una distribuzione normale ed in più i grafici sono fatti con i missing ,ancora non ho imputato i missing. 



**Missing e imput missing**
Vedo distribuzione missing ed elimino se non importanti le variabili con più del 60% di missing,valuta sempre se sono importanti
* Elimino variabili con più del 60% percento di missing
* Inputo i missing 
* Vedi se non cambi la distribuzione graficamente delle variabili

_Elimino variabili con più del 60% percento di missing_
Se voglio eliminare le variabili con più del 60 percento di missing:
```
def missing(df):
    threshold = 0.60
    result = df.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns if c not in('label','key')]).toPandas().T.reset_index()
    result.columns = ['Variabili', 'count']
    countNull =spark.createDataFrame(result)

    
    count_ = df.count() 
    percent  = countNull.withColumn('perc',(F.col('count')/count_)*100)
    listdrop = percent.filter(F.col('perc')>threshold).rdd.map(lambda row : row[0]).collect()
    print(listdrop)
    df = df.drop(* listdrop)
    return  df
```

Importante: valuta sempre quali solo le variabili che stai eliminando.

**Inputo i missing**
La mediana è spesso una scelta migliore della media. La mediana garantisce che metà dei dati sia superiore al valore dato e metà dei dati sia inferiore. La media, al contrario, è vulnerabile agli outlier.Importante se hai una variabile che ha tanti missing va in errore devi eliminare,con il passo precedente
``` 
def get_imputer(df):
        from pyspark.ml.feature import Imputer
        float_cols = [col for col,col_type in df.dtypes if col_type == 'double']
        imputer = Imputer(inputCols=float_cols, \
            outputCols=float_cols).setStrategy("median")
        out_df = imputer.fit(df).transform(df)
        return out_df 

    df = get_imputer(df) 
 ```

**Vedi se non cambi la distribuzione graficamente delle variabili**
Per vedere se cambia la distribuzione prima e dopo l’imputazione dei missing è meglio crearmi le tabelle imputate con il prefix,modifico la query precedente
```
def get_imputer(df):
    from pyspark.ml.feature import Imputer
    float_cols = [col for col,col_type in df.dtypes if col_type == 'double']
    imputer = Imputer(inputCols=float_cols, \
        outputCols=[f'{f}_imputer' for f in float_cols]).setStrategy("median")
    out_df = imputer.fit(df).transform(df)
    return out_df 

df = get_imputer(df) 
```
Adesso faccio i grafici
Devo prendere le stesse colonne normali e quelle inputate con la mediana
```
import seaborn as sns
import matplotlib.pyplot as plt

def grap(no_trasformation_1_1):
    df = no_trasformation_1_1
    float_cols = [col for col,col_type in df.dtypes if col_type == 'double']
    col_inputer = [i for i in float_cols if '_imputer' in i]
    col = [i for i in float_cols if '_imputer' not in i]
    ll_insieme = []
    for i in col_inputer:
        for j in col:
            if j in i:
               ll_insieme.append(j),ll_insieme.append(i)

    df = no_trasformation_1_1.toPandas()
    sns.set_style('dark')
    fig = plt.figure(figsize = (20,20))
    # vedo solo le prime n colonne 
    n_colonne = 10
    ll_insieme = ll_insieme [:n_colonne ]

    k=0
    for i in range(0,len(ll_insieme)):
        ax = fig.add_subplot(n_colonne, 2, i+1)
        sns.distplot(df[ll_insieme[i]],color = 'teal')
        k = k + 1
        if k == len(ll_insieme): break
    fig.tight_layout()
    plt.tight_layout()
    plt.show()

```
![image](https://user-images.githubusercontent.com/18244055/231714938-4d58d832-46cf-4480-a92d-b3e6b618048e.png)

Ha destra hai la variabile normale a sinistra quella inputata

**Eliminazione Variabili con poca varianza e duplicate**
Dai modelli si eliminano le variabili che hanno varianza bassisima.L’ho applico al dataset con i valori missing inputati,prova a farlo anche per un dataset che non ha missing inputati:
```
import numpy as np
from sklearn.feature_selection import VarianceThreshold

#eliminazione variabili con  varianza zero
# si effettua solo sulle variabili numeriche
df = miss_imputation.toPandas()
colonne_numeriche = df.select_dtypes([np.number]).columns
num_const=VarianceThreshold(threshold=0)
num_const.fit(df[colonne_numeriche])
variabili_numeriche_con_zero_variance = list(set(df[colonne_numeriche].columns) - set(colonne_numeriche[num_const.get_support()]))
print(f'variabili con varianza zero = {variabili_numeriche_con_zero_variance}')
```
mi ha restituito una lista contenente un elenco di variabili
```
variabili con varianza zero = ['TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_sum_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_count_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_max_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_90_perc_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_sd_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_median_feature_over_12month']
```
Posso eliminare anche le variabili che hanno un solo valore :
```
#eliminazione di colonne che contengono quasi un solo valore
# sono quelle variabili che hanno un valore pari al 99% del totale

soglia =0.999 # puoi ridurre la soglia
variabili_quasi_costanti=[]
num_row = df.shape[0]
for col in df.columns:
    top_val = (df[col].value_counts()/num_row).sort_values(ascending=False).values[0]
    if top_val >= soglia:
        variabili_quasi_costanti.append(col)
```
mi restituisce un elenco
```
variabili costanti = ['TRANSACTIONAL_DATA_ENTRATE_insurance_model_amount_median_feature_over_12month', 'TRANSACTIONAL_DATA_ENTRATE_taxes_model_amount_median_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_legals_model_amount_max_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_legals_model_amount_median_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_legals_model_amount_90_perc_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_max_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_sum_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_sd_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_count_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_median_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_90_perc_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_school_and_education_model_amount_max_feature_over_12month']
```
anche queste variabili posso essere eliminate.
Ci potrebbero essere variabili duplicate,contenete le stesse info.
```
# dupicazione di colonne (colonne uguali) questa temo che possa esplodere con dataset molto grandi
#non ho capito se ti restituisce le due  colonne duplicate o le colonne che sono duplicate ad altre verifica
X_train_transposed = df.T
dup_cols=X_train_transposed[X_train_transposed.duplicated()].index.tolist()
print(f'variabili duplicate ={dup_cols}')
    
return spark.createDataFrame(df[dup_cols])
```
ti restituisce un elenco di variabili che hanno gli stessi valori in questo caso eliminane una delle due.


 **OUTLIERS**
Alla fine se vuoi una funzione che ti elimina tutte le righe delle colonne che sono degli outliers con questa funzione risolvi tutto la vedi nell’esempio 3.Vedi anche il secondo metodo che utilizza dei dizionari per cui posso utilizzare per creare delle nuove colonne.
In questo argomento vedremo :
* Come identificare gli outliers graficamente 
* Outliers di molte variabili 
* Filtrare tutte le variabili con outliers
Vedi tutti è tre gli esempi sono fondamentali, il terzo è quello che ti automatizza tutto,uso questo terzo metodo.
**Come identificare gli outliers graficamente**
I valori anomali sono punti di dati in un set di dati che si trovano lontano dagli altri punti dati. L’identificazione di valori anomali è uno dei passaggi principali nella preparazione dei dati nella scienza dei dati. Più errori si hanno nel set di dati più l'asimmetria si ha nei modelli predittivi.
In questo post ho intenzione di mostrarvi come Spark ci consente di rilevare i valori anomali in un set di dati.
Per fare ciò, ho scelto il set di dati Titanic che ho ricevuto da Kaggle.com
Dopo aver scaricato il set di dati e attivato Spark 2.2 con Spark Notebook e poi inizializzato Spark Session, ho creato un Dataframe:
```
import os
from pyspark import SparkContext
from pyspark.sql import SQLContext
import pyspark.sql.functions as F
import pandas as pd
from pyspark.sql.types import StringType, StructField, StructType, IntegerType, DoubleType

os.environ['SPARK_HOME'] = "/MioLavoro/Programmi/spark-2.4.0-bin-hadoop2.7"

sc = SparkContext("local[*]", "Simple App")
sc.setLogLevel('WARN')
sc.setLogLevel('OFF')
spark = SQLContext(sc)

mySchema = StructType([StructField("PassengerId", IntegerType(), True)
                       , StructField("Survived", IntegerType(), True)
                       , StructField("Pclass", IntegerType(), True)
                       , StructField("Name", StringType(), True)
                       , StructField("Sex", StringType(), True)
                       , StructField("Age", DoubleType(), True)
                       , StructField("SibSp", IntegerType(), True)
                       , StructField("Parch", IntegerType(), True)
                       , StructField("Ticket", StringType(), True)
                       , StructField("Fare", DoubleType(), True)
                       , StructField("Cabin", StringType(), True)
                       , StructField("Embarked", StringType(), True)])
#First load dataframe by schema
titanic_train = pd.read_csv("/MioLavoro/R-gui/titanic_train.csv")
titanic = spark.createDataFrame(titanic_train, mySchema)

titanic.show()
titanic.printSchema()
```
![image](https://user-images.githubusercontent.com/18244055/231715704-0db057e6-f2e0-4287-b973-4d3d85696929.png)

seleziono  la feature "Fare" e vedere il riepilogo delle statistiche di base quali: min, max, media e così via:
```
fare = titanic.select('Fare').describe()
fare.show()
```
![image](https://user-images.githubusercontent.com/18244055/231715790-809198f0-38ae-4d19-b720-917e632d4b05.png)

Nonostante l'enorme variazione indicata da Intervallo da 0 a 512, la sua Media è solo 32. Ciò significa che se li si ordina su un asse, la maggior parte di essi si radunerà nella parte sinistra.
Per ottenere una migliore comprensione, lascia che disegni un grafico a dispersione per osservare la dispersione. Per disegnare un grafico a dispersione in Spark Notebook è necessario un set di dati e due colonne come asse X e Y, quindi inserire la classe **ScatterPlot**:
```
perPlot = titanic.groupBy('Fare').count().orderBy('Fare')
perPlotPandas = perPlot.toPandas()

perPlotPandas.plot.scatter(x='Fare', y='count', c='DarkBlue')
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231716186-6fa922fd-2c29-40d0-b489-4648f79f6910.png)
 
Come puoi vedere, oltre il 90% dei record è inferiore a 100 e i valori anomali sono esposti nella parte destra.
Poiché mi baso sulla misurazione numerica più della visualizzazione, ho intenzione di eseguire un bucketize dei record per misurare la distribuzione. Dividiamo i record in 5 bins nell'intervallo da 0 a 100, tra 100 a 200, da 200 a 300, da 300 a 400 e oltre i 400:
```
from pyspark.ml.feature import Bucketizer
# Transform original data into its bucket index.
bucketedData = bucketizer.transform(titanic)
bucketedData.show()

bucketedData.groupBy('bucketedFare').count().show()
```
![image](https://user-images.githubusercontent.com/18244055/231716299-5283f3c4-969e-4477-a082-700d0fdec95b.png)

OK. circa il 90% dei record si trova nel bucket0 che dimostra la trama di scatter.
Ora abbiamo scoperto che il nostro set di dati è infetto da valori anomali. Ma quali dati devono essere considerati come valori anomali? Hai più opzioni. Dato che questo post è incentrato su Spark, intendo usare un'opzione che Spark fornisce 

L’ "approxquantile" per calcolare IQR. Se hai lavorato con Box Plot sai cosa sto per dire.
Se si dispone un set di dati ordinati , la prima metà dei dati viene chiamata Mediana (o Q2 nel contesto di IQR). Quindi dividere il set di dati in base alla Mediana:
* Q1 è la metà della prima metà (25%).
* Q3 è il terzo quartileè la metà della seconda metà (75%).
L'intervallo interquartile (IQR) è = Q3 - Q1
 
![image](https://user-images.githubusercontent.com/18244055/231716473-b33f111a-16a6-47ac-93c6-c65408cb9a18.png)

Una volta trovato IQR, Q1, Q3, calcoliamo i limiti e i dati fuori da questo limite sono potenzialmente anomali:

* limite inferiore: Q1 - 1,5 * IQR
* confine superiore: Q3 + 1,5 * IQR

quindi chiamiamo il metodo "approxquantile" con i seguenti parametri:

1. col: String: i nomi delle colonne numeriche
2. Array [Double]: un elenco di probabilità quantili Ogni numero deve appartenere a [0, 1]. Ad esempio 0 è il minimo, 0.5 è la mediana, 1 è il massimo
3. relativeError: la precisione del target relativo da raggiungere (maggiore o uguale a 0). Se impostato su zero, vengono calcolati i quantili esatti, che potrebbero essere molto costosi. Si noti che i valori superiori a 1 sono accettati ma danno lo stesso risultato di 1.
Infine filtriamo i record fuori dal limite:
```
from pyspark.sql import DataFrameStatFunctions as statFunc
q1_q3 = statFunc(titanic).approxQuantile( "Fare", [0.25, 0.75], 0)
```

Ho messo 0 alla fine ,in modo che mi restituisca i valori dei Quantili esatti e non approssimati.
Se adesso printo
```
print q1_q3
```
![image](https://user-images.githubusercontent.com/18244055/231716646-91b42c92-9e47-405a-bf9e-cb6bb6b7a7c4.png)
 
Per estrarre il primo quantile 
```
q1_q3[0]
q1_q3[1]
```
![image](https://user-images.githubusercontent.com/18244055/231716771-6102ed41-3a31-4158-9950-4193bd16343e.png)
 
Adesso mi calclo IQR e il limite inferiore e superiore
**IQR = Q3 - Q1**
Il limite inferiore e superiore
**Low = Q1 - 1,5 * IQR**
**Up = Q3 + 1,5 * IQR**
calcolati in Pyspark
```
IQR = q1_q3[1] - q1_q3[0]
low = q1_q3[0] - (1.5 * IQR)
up = q1_q3[1] + (1.5 * IQR)
```
![image](https://user-images.githubusercontent.com/18244055/231716990-fe237199-51ed-4c9c-b757-0609494e5e7b.png)

Ora costruiamo il dataframe senza outlier ,eliminando i valori sotto il numero inferiore e quelli sopra il limite superioree  tracciamo di nuovo il plot:
```
titanic = titanic.filter((F.col('Fare') > low) & (F.col('Fare') < up))
perPlot = titanic.groupBy('Fare').count().orderBy('Fare')
perPlotPandas = perPlot.toPandas()
perPlotPandas.plot.scatter(x='Fare', y='count', c='DarkBlue')
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231717065-262feb7f-8e28-4cb0-b2de-ef44ab85dc33.png)

Come puoi vedere i punti dati maggiori di 65 sono considerati come valori anomali.
Si prega di notare che ho intenzione di mostrare la capacità di Spark di rilevare valori anomali ma trattare i valori anomali e quale approccio è migliore è la tua arte.

**2.Outliers di molte variabili** 

Parto dal DataFrames titanic che ho caricato prima

![image](https://user-images.githubusercontent.com/18244055/231717163-89f4d0ce-096d-4bda-bd72-eacb36579cd3.png)

come visto prima rivedo i tipi delle colonne:
```
titanic.printSchema()
```
![image](https://user-images.githubusercontent.com/18244055/231717571-9a45fc0a-c02a-4c0f-a58c-4b0570b68b3e.png)
 
lo faccio solo per 2  fetures:
```
lista = ['Fare', 'Age']
```
mi sono creato una lista contenente i loro nomi. Calcolo i valori anomali solo per queste colonne.
Mi calcolo Q1 e Q3 con approxQuantile come fatto prima , però lo faccio per tutte le colonne della lista.
**N:B: quello che vedi da adesso in poi lo devi imparare bene , perché è spettacolare su come lavorare con i dizionari e con Pyspark:**
```
bounds = {
    c: dict(
        zip(["q1", "q3"], titanic.approxQuantile(c, [0.25, 0.75], 0))#sono due liste che vengono zippate
    )
    for c in titanic.columns if c in lista
}
```
Questo mi crea un dizionario contenente il Q1 e Q3 per ogni ferature della lista
![image](https://user-images.githubusercontent.com/18244055/231717860-6575824a-e4b4-4c97-bc25-708581f3f00e.png)

Adesso aggiungo i valori 
Low = Q1 - 1,5 * IQR
Up = Q3 + 1,5 * IQR
Al dizionario bounds che  mi sono creato:
```
for c in bounds:
    print c
    iqr = bounds[c]['q3'] - bounds[c]['q1']
    bounds[c]['lower'] = bounds[c]['q1'] - (iqr * 1.5)#aggiungo al dizionario lower ed il suo valore
    bounds[c]['upper'] = bounds[c]['q3'] + (iqr * 1.5)#aggiungo al dizionario upper ed il suo valore
```
 
Adesso mi creo tante colonne per quante sono quelle nella lista ,con _out finale, in cui valgono 1 per le righe per quella colonna outliers.
```
titanic = titanic.select(
    "*",#seleziona tutte le colonne del Dataframes 
    *[
        F.when(
            F.col(c).between(bounds[c]['lower'], bounds[c]['upper']),
            0
        ).otherwise(1).alias(c+"_out")
        for c in titanic.columns if c in lista
    ] #aggiungo le nuove colonne
)
```
![image](https://user-images.githubusercontent.com/18244055/231718014-d2386938-ddb4-43d2-921d-7702ff8dbaac.png)
  
adesso dovrei filtrare le nuove colonne valorizzate a 0, che non sono i valori anomali:
```
titanic = titanic.filter((F.col('Age_out') == 0) & (F.col('Fare_out') == 0))
```

N:B: Verifica sempre quante righe hai eliminato
 
**3.Filtrare tutte le variabili con outliers**

La parte di prima la posso ulteriormente automatizzare senza crearmi delle variabili dummy e poi mettere nel filter tutte le colonne.
```
from pyspark.sql.functions import *
from functools import reduce
from operator import and_ ,or_
import pyspark.sql.functions as F
```
scelgo le variabili su cui voglio calcolare gli outliers:
```
variabili = ['Age', 'Fare']
```

posso mettere tutte le colonne numeriche che voglio ,ricordati non devi avere dei missing nei dati
```
def iqr_filter(df, cols, relativeError=0):
    # Find quantiles
    quantiles = (df.approxQuantile(cols, [0.25, 0.5, 0.75], relativeError))
    # Creo upper e lover
    upper = [q3 + 1.5 * (q3 - q1) for q1, _, q3 in quantiles]
    low = [q1 - 1.5 * (q3 - q1) for q1, _, q3 in quantiles]
    # creo le due espressioni da mettere nella where
    expr  = reduce(and_, [col(c) > t for c, t in zip(cols, low)])
    expr2  = reduce(and_, [col(c) < t for c, t in zip(cols, upper)])
    # Filter
    return df.where(expr &expr2)
```

Adesso la  applico al datafames
```
dataframesFiltrato = iqr_filter(dataF,variabili)
```
Vediamolo pezzo per pezzo :
```
quantiles = (df.approxQuantile(cols, [0.25, 0.5, 0.75], relativeError))
# mi restituisce 
[[6.0, 24.0, 35.0], [7.8958, 14.4542, 31.0]]
```
è una lista di liste in cui la prima contiene il q1 =6.0 della variabile Age, la mediana =24 e q3 =35 ,mentre la seconda lista contiene i valori della variabile Fare 
```
upper = [q3 + 1.5 * (q3 - q1) for q1, _, q3 in quantiles]
low = [q1 - 1.5 * (q3 - q1) for q1, _, q3 in quantiles]
#mi restituiscono I valori upper e low delle due variabili
upper = [78.5, 65.6563]
low = [-37.5, -26.7605]
```

Adesso con reduce mi calcolo un tipo nuovo prima per il low
```
expr  = reduce(and_, [col(c) > t for c, t in zip(cols, low)])
Column<b'((Age > -37.5) AND (Fare > -26.7605))'>
#Adesso per gli upper
expr2  = reduce(and_, [col(c) < t for c, t in zip(cols, upper)])
Column<b'((Age < 78.5) AND (Fare < 65.6563))'>
#E alla fine con queste due espressioni le posso mettere nella where
df.where(expr &expr2)
```

**Filtare righe partendo da una lista di liste**
Posso utilizzare questo metodo per filtare dei valori Esempio se mi creo una lista di liste con valori scelti da me
```
thresholds2 = [[-37.5,78.5],[-26.7605,65.6563]]
expr  = reduce(and_, [col(c) > t for c, t in zip(variabili, [item[0] for item in thresholds2])])

Column<b'((Age > -37.5) AND (Fare > -26.7605))'>
```
Posso mettere anche un or 
```
expr2  = reduce(or_, [col(c) < t for c, t in zip(variabili, [item[1] for item in thresholds2])])
Column<b'((Age < 78.5) OR (Fare < 65.6563))'>
```
e poi le metto in where
```
df.where(expr &expr2)
```

**Standardizzazione delle Varibili**

Quando standardizzare i dati:

1- PRIMA DELLA PCA:
Nell'analisi dei componenti principali, le funzionalità con varianze elevate / ampie gamme, ottengono più peso rispetto a quelle con varianza bassa e, di conseguenza, finiscono per dominare illegalmente i primi componenti principali (componenti con la varianza massima). Ho usato la parola "Illegittimamente" qui, perché la ragione per cui queste caratteristiche hanno variazioni elevate rispetto alle altre è solo perché sono state misurate su scale diverse.La standardizzazione può impedirlo, dando lo stesso peso a tutte le features.

2- PRIMA DEL CLUSTER:

I modelli di clustering sono algoritmi basati sulla distanza, al fine di misurare le somiglianze tra osservazioni e cluster di moduli usano una metrica della distanza. Pertanto, le funzionalità con intervalli elevati avranno un'influenza maggiore sul clustering. Pertanto, è richiesta la standardizzazione prima di creare un modello di clustering.

3- PRIMA DI KNN:

k-nn è un classificatore basato sulla distanza che classifica le nuove osservazioni in base a misure di somiglianza (ad es. metriche della distanza) con osservazioni etichettate del set di addestramento. La standardizzazione fa sì che tutte le variabili contribuiscano equamente alle misure di somiglianza.

4- PRIMA DI SVM
Support Vector Machine cerca di massimizzare la distanza tra il piano di separazione e i vettori di supporto. Se una features ha valori molto grandi, dominerà su altre features quando si calcola la distanza. Quindi la standardizzazione dà a tutte le caratteristiche la stessa influenza sulla metrica della distanza.
5- PRIMA DI MISURARE L'IMPORTANZA VARIABILE NEI MODELLI DI REGRESSIONE (anche la Logistica)
È possibile misurare l'importanza delle variabili nell'analisi di regressione, adattando un modello di regressione utilizzando le variabili indipendenti standardizzate e confrontando il valore assoluto dei loro coefficienti standardizzati. Ma se le variabili indipendenti non sono standardizzate, il confronto dei loro coefficienti diventa insignificante.

6- PRIMA DELLA REGRESSIONE DI LASSO E RIDGE
Le regressioni di LASSO e Ridge pongono una penalità sull'entità dei coefficienti associati a ciascuna variabile. E la scala delle variabili influenzerà la penalità che verrà applicata ai loro coefficienti. Perché i coefficienti di variabili con varianza elevata sono piccoli e quindi meno penalizzati. Pertanto, è necessaria la standardizzazione prima di adattare entrambe le regressioni.
Quando non standardizzare i dati.

1-MODELLI DI REGRESSIONE LOGISTICA E BASATI SU ALBERI

Gli algoritmi di regressione logistica e basati su albero come Albero decisionale, Foresta casuale e potenziamento del gradiente, non sono sensibili all'entità delle variabili. Quindi la standardizzazione non è necessaria prima di montare questo tipo di modelli.Anche se in casi di Regressione per gli alberi ha funzionato scalere le feature.
Ecco l’articolo letto:
Ha condotto un buon caso di studio su come l'errore di classificazione viene drasticamente ridotto applicando la standardizzazione e la normalizzazione dei dati delle features. Funzionerà nella maggior parte dei problemi di previsione dell'apprendimento supervisionato.
Tuttavia, ho avuto alcuni problemi quando l'applicazione di questo tipo di pre-elaborazione ha effettivamente aumentato il rapporto di errore (cosa interessante che ha influenzato i modelli di albero di aumento del gradiente più importanti - xgboost e lightgbm). Pertanto ho imparato a provare sempre alcuni esperimenti con e senza funzionalità di normalizzazione / ridimensionamento per vedere come funziona per un problema specifico.Quindi nel caso di Regressione anche se usi Alberi fai una prova anche scalando le variabili. Per la classificazione ho visto ,puoi vedere documento lightGBM è ininfluente.
La  standardization delle features va fatta post imputazione dei missing.
Prometeia: per il modello credit Ras ha inputato i missing con la mediana e poi standardizzato:
Il primo passo che hanno fatto è elimnare le variabili con più del 55% di missing:
```
def missing(dropColumns):
    result = dropColumns.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in dropColumns.columns if c not in('label','key')]).toPandas().T.reset_index()
    result.columns = ['Variabili', 'count']
    countNull =spark.createDataFrame(result)
    count_ = dropColumns.count() 
    percent  = countNull.withColumn('perc',(F.col('count')/count_)*100)
    listdrop = percent.filter(F.col('perc')>55).rdd.map(lambda row : row[0]).collect()
    print(listdrop)
    df = dropColumns.drop(* listdrop)
    return  df
```

poi inputato i missing con la mediana:
```
def fill_missing_with_median(drop_na_null_cols):
    '''
    Fills missing values with median value
    '''
    def get_imputer(df):
        from pyspark.ml.feature import Imputer
        float_cols = [col for col,col_type in df.dtypes if col_type == 'double']
        imputer = Imputer(inputCols=float_cols, \
            outputCols=float_cols).setStrategy("median")
        out_df = imputer.fit(df).transform(df)
        return out_df 
```

poi standardizzato :

```
def min_max_scaled(Vector_Assembler):
    VectorAssembler = Vector_Assembler

    def add_min_max_scaler(df, input_col='correlation_features', \
                           output_col='scaled_features'):

        from pyspark.ml.feature import MinMaxScaler 

        scaler = MinMaxScaler(inputCol=input_col, outputCol=output_col)
        model = scaler.fit(df)
        out_df= model.transform(df)
        print(scaler.getMax(),scaler.getMin())
        return out_df

    return add_min_max_scaler(VectorAssembler)
```

Nota: la standardizzazione che funziona meglio è quella che :
![image](https://user-images.githubusercontent.com/18244055/231722781-fa196c6f-64b9-4dec-ae14-b4f5723c85fa.png)

 
Verifica se MinMaxScaler fa qesto di pyspark.
Attento : il metodo usato da Prometeia non va bene per un modello di Classificazione,una volta che hanno scalato dividono il train dal test e validation ,ma cosi non va bene,il metodo che devi fare e scalare post divisione train ,test e validation ,fai apprendere lo scaler sul train e lo applichi a test e validation.

**Ecco come  Fa Manuel che è la cosa giusta.**
```
label_col = 'label'
features_col = [col for col in sdf.columns if col != label_col]

# Assembly the vector column (this is required by StandardScaler and other components)
assembler = VectorAssembler(inputCols=features_col, outputCol='features')
sdf = assembler.transform(sdf)
metadata = sdf.schema['features'].metadata  # Take the metadata with the original column names
```
La prima cosa che fa è predere tutto il DataFrames Spark è mette le variabili in un VectorAssembler.

Dopo splitta train e test e validation
```
# Split train/validation/test sets in a stratified way (with Spark)
sdf_train, sdf_test = model_selection.train_test_split(sdf, test_size=0.20, stratify_col=label_col)
sdf_train, sdf_val = model_selection.train_test_split(sdf_train, test_size=0.25, stratify_col=label_col)
```

poi Scala sul training:
```
# Standardize features
scaler = StandardScaler(inputCol='features', outputCol='scaledFeatures', withStd=True, withMean=True)
scaler_fit = scaler.fit(sdf_train)  # Fit on the training set
sdf_train = scaler_fit.transform(sdf_train)
```
infine applica sul test e validation quello che ha imparato dal training.Questo è fondamentale, è il modo giusto ,non devi rifare il fit su validation e il test e applicare ,ma applicare l’ equazione del test.
```
sdf_val = scaler_fit.transform(sdf_val)
sdf_test = scaler_fit.transform(sdf_test)
```

Per estrarre il nome delle colonne per poi metterle nel modello basta che fai:
```
def extract(row):
    return (row.cust_segment_cd_desc,row.cust_prof_activity_cd_desc,row.ndg_province,row.label, )+tuple(row.scaledFeatures.toArray().tolist())

final_data = scaledData.select("cust_segment_cd_desc","cust_prof_activity_cd_desc","ndg_province","label","scaledFeatures").rdd.map(extract).toDF(["cust_segment_cd_desc","cust_prof_activity_cd_desc","ndg_province","label"] + double_cols)
```
la perte importante è row.scaledFeatures che avevi messo nello StandarScaler come output outputCol="scaledFeatures".

Quidi se applichi dopo il VectoAssembler delle trasformazioni di Spark ml devi ricordariti l’output e quindi usare questo metodo di estrazione delle variabili

**Tipi di Scaler**
Nota: Alla fine i due scaling che non sono condizionati dalla presenza degli outliers sono :
* RobustScaler
* QuantileTrasformer

Vediamo i diversi tipi di scaler.
Ogni trasformazione viene tracciata mostrando due funzioni trasformate, con il diagramma a sinistra che mostra l'intero set di dati e la destra ingrandita per mostrare il set di dati senza i valori anomali marginali. Una grande maggioranza dei campioni è compattata in un intervallo specifico, [0, 10] per il reddito mediano e [0, 6] per il numero di famiglie. Nota che ci sono alcuni valori anomali marginali (alcuni blocchi hanno più di 1200 famiglie). Pertanto, una pre-elaborazione specifica può essere molto utile a seconda dell'applicazione. Di seguito, presentiamo alcune intuizioni e comportamenti di tali metodi di pre-elaborazione in presenza di valori anomali marginali.
![image](https://user-images.githubusercontent.com/18244055/231724174-d461f182-cd6f-4f94-bcf9-96e4a7b2f759.png)
 
il grafico a sinistra è uno zoom di quello a destra.

**StandardScaler**
StandardScaler rimuove la media e ridimensiona i dati in base alla varianza dell'unità. Tuttavia, gli outlier hanno un'influenza nel calcolare la media empirica e la deviazione standard che riducono l'intervallo dei valori delle caratteristiche come mostrato nella figura a sinistra in basso. Si noti in particolare che poiché i valori anomali su ciascuna caratteristica hanno dimensioni diverse, la diffusione dei dati trasformati su ciascuna caratteristica è molto diversa: la maggior parte dei dati si trova nell'intervallo [-2, 4] per la caratteristica di reddito mediano trasformata mentre la stessa i dati vengono compressi nell'intervallo più piccolo [-0,2, 0,2] per il numero trasformato di famiglie.
![image](https://user-images.githubusercontent.com/18244055/231724234-455f4bc3-1638-4bd6-a03b-6aacbb70edcf.png)
 
StandardScaler non può quindi garantire scale di caratteristiche bilanciate in presenza di valori anomali.

 
![image](https://user-images.githubusercontent.com/18244055/231724268-58071a26-5c7e-4b07-8ac9-1d4fec1b33bd.png)


**MinMaxScaler**
MinMaxScaler ridimensiona il set di dati in modo tale che tutti i valori delle funzionalità siano compresi nell'intervallo [0, 1], come mostrato nel riquadro di destra in basso. Tuttavia, questo ridimensionamento comprime tutti gli inlier nell'intervallo ristretto [0, 0,005] per il numero trasformato di famiglie.
Come StandardScaler, MinMaxScaler è molto sensibile alla presenza di valori anomali.

![image](https://user-images.githubusercontent.com/18244055/231724329-68d8558e-f44b-4639-b509-2c1d9e12291e.png)
 
![image](https://user-images.githubusercontent.com/18244055/231724349-5a3f9914-23b7-4a65-b8f4-d38632797921.png)

Questa trasformazione è la meno indicata ,era quella usata Da Renzo nelle serie,come vedi riduce molto la varianza ,quindi meglio non usarla.


**Normalizer**
Il normalizzatore ridimensiona il vettore per ogni campione in modo che abbia una norma unitaria, indipendentemente dalla distribuzione dei campioni. Può essere visto su entrambe le figure sottostanti in cui tutti i campioni sono mappati sul cerchio unitario. Nel nostro esempio le due funzionalità selezionate hanno solo valori positivi; pertanto i dati trasformati si trovano solo nel quadrante positivo. Questo non sarebbe il caso se alcune caratteristiche originali avessero un mix di valori positivi e negativi.

![image](https://user-images.githubusercontent.com/18244055/231724414-0134686d-1800-4ebe-ac15-02fc356f580f.png)


**RobustScaler**
A differenza dei precedenti scaler, le statistiche di centratura e ridimensionamento di questo scaler si basano su percentili e non sono quindi influenzate da un numero limitato di valori anomali marginali molto grandi. Di conseguenza, l'intervallo risultante dei valori delle feature trasformate è maggiore rispetto ai precedenti scaler e, cosa ancora più importante, sono approssimativamente simili: per entrambe le feature la maggior parte dei valori trasformati si trova in un intervallo [-2, 3] come si vede nello zoom- in figura. Si noti che gli stessi valori anomali sono ancora presenti nei dati trasformati. Se è desiderabile un ritaglio anomalo separato, è necessaria una trasformazione non lineare (vedere di seguito).

![image](https://user-images.githubusercontent.com/18244055/231724464-b64ad0a6-63a9-4a18-85cd-ced85c30ac40.png)
 

**QuantileTransformer (uniform output)**

[QuantileTransformer applica una trasformazione non lineare in modo tale che la funzione di densità di probabilità di ciascuna caratteristica sia mappata su una distribuzione uniforme. In questo caso, tutti i dati saranno mappati nell'intervallo [0, 1], anche gli outlier che non possono più essere distinti dagli inlier.](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_all_scaling.html#quantiletransformer-uniform-output)

[Come RobustScaler, QuantileTransformer è robusto per i valori anomali, nel senso che l'aggiunta o la rimozione di valori anomali nel set di addestramento produrrà all'incirca la stessa trasformazione sui dati dati. Ma contrariamente a RobustScaler, QuantileTransformer farà anche collassare automaticamente qualsiasi valore anomalo impostandoli sui limiti di intervallo definiti a priori (0 e 1).](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_all_scaling.html#quantiletransformer-uniform-output)

 ![image](https://user-images.githubusercontent.com/18244055/231724509-b408fc9e-ab20-4d02-b9d9-5c80b42d29cc.png)


**Relazione con variabile Target**

Prendo alcune variabili e vedo la relazione con la variabile Target.
```
import seaborn as sns
import matplotlib.pyplot as plt
sns.set()   
sns.set_style('whitegrid')
# https://arabicprogrammer.com/article/88922313914/
df = complete_2019_distinct_df.select('label','min_mesi_erogazione_pp','acct_mindt_finanziamenti','trans_cc_neg_prelievi_l1m_n','trans_cc_neg_prelievi_l3m_n')
X = df.toPandas()
y = X.pop('label')
X = X.to_numpy()

fig, axes = plt.subplots(1, X.shape[1], figsize=(15, 4))
for i in range(X.shape[1]):
    for label in (0, 1):
        sns.kdeplot(X[y == label, i], label=str(label), ax=axes[i])
    axes[i].legend(title='class')
    axes[i].set_xlabel('Feature x[{}]'.format(i))
    axes[i].set_ylabel('Density')

plt.tight_layout()
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231724697-1feaf08d-2ff4-4704-a8eb-893b0e830743.png)

Prendo ad esempio 2 variabili continue e vedo la relazione con variabile target:
```
import matplotlib.pyplot as plt
import seaborn as sns
def numeric(complete_2019_distinct_df):

    colonne =['tan_last_pp','n_mesi_residui_last_pp','label']
    df =complete_2019_distinct_df.select(*colonne).fillna(0).toPandas()

    colonne.remove('label') 
    rows, cols = len(colonne), 2 #numero di righe quante seono le variabili e numero di colonne 2
    fig, ax = plt.subplots(rows, cols,
                        sharex='row', 
                        sharey='col', figsize=(15,8))

    fig.tight_layout(pad=3.0)
    rr = range(len(colonne))
    for row in zip(rr,colonne):
        for col in range(2):
            if col == 0:
                ax[row[0], col].twinx().twiny()
                #.set_title(row[1], fontsize='large', loc='center', y=1.10)#con y =1.0 evito la sovrapposizione del titolo con le misure
                sns.kdeplot(df[row[1]][df.label == 1], color="darkturquoise", shade=True,Label='si')
                sns.kdeplot(df[row[1]][df.label == 0], color="lightcoral", shade=True,Label='no')
                plt.legend() 

            if col == 1:
                ax[row[0], col].twinx().twiny().set_title(row[1], fontsize='large')
                sns.violinplot(x='label', y=df[row[1]], data=df,legend_out=False) # metto .twinx() e twiny altrimenti i due grafici hanno le stesse scale e non vanno bene
    fig.tight_layout() 
    plt.show()
```
 
![image](https://user-images.githubusercontent.com/18244055/231724822-5d232ab5-3283-4199-b457-3a9f2ceeecd6.png)

Questi grafici però non ti dicono molto una cosa che puoi fare è analizzare una variabile vs la target.
Bucketizzo la variabile continua in 6 o più bucket e conto la propozione di 1 all’interno dei singoli bucket
```
def quantile(base_model_1, complete_2019_distinct_df):
    from pyspark.ml.feature import QuantileDiscretizer
    

    features = ['numero_mesi_erogazione_last_pp']
    df = complete_2019_distinct_df.select(features)

    steps = QuantileDiscretizer(numBuckets=6,inputCol='numero_mesi_erogazione_last_pp',outputCol='discretized')\
        .fit(df).transform(df)

    rr = steps.groupby('discretized').agg(
        F.min('numero_mesi_erogazione_last_pp').alias('min'),
        F.max('numero_mesi_erogazione_last_pp').alias('max'),
        F.count("*").alias('n'),
        (F.sum('label') /F.count("*")).alias('label')
    )

    return rr
```
 
![image](https://user-images.githubusercontent.com/18244055/231724912-e464a16f-acb4-48bf-98a3-262fb22524a5.png)

Come vedi nel primo bucket che va da 0.03 a 12 ho un probabilità di 1 pari al 9%.Se vedi è decresente man mano che aumentanoi mesi.
N:B prova a fare più bucket più di 6,vedi se ci sono picchi o meno cosi si affoga un po’ tutto
Posso fare un grafico che ho trovato in un librto.Prima cosa devi trasformare la variabile continua in intero:

```
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.ticker as plticker
def numeric_1(complete_2019_distinct_df):

    colonne =['tan_last_pp','n_mesi_residui_last_pp','label']
    df =complete_2019_distinct_df.select(*colonne).fillna(0)\
        .withColumn('tan_last_pp',F.col('tan_last_pp').cast('integer')).toPandas()
    plot_prob_progression(df.tan_last_pp, df.label ,x_intervals=10,use_quartiles=True, xlabel='Tan ultimo Prestito',title='Probability of Tan ultimo Prestito', mean_line=True)
    plt.tight_layout()
    plt.show()
    return None
```
Metto in relazione la variabile target con la variabile 'tan_last_pp'
![image](https://user-images.githubusercontent.com/18244055/231725089-910258df-44f3-4534-8482-2b8ff31f68d6.png)

La probabilità più alta del 8% la ho tra i tan 5-6%.
Questa la funzione plot_prob_progression
```
def plot_prob_progression(x, y, x_intervals=7, use_quartiles=False,\
                          xlabel=None, ylabel=None, title=None, model=None, X_df=None, x_col=None,\
                         mean_line=False, figsize=(12,6), x_margin=0.01):
    if isinstance(x, list): x = np.array(x)
    if isinstance(y, list): y = np.array(y)
    if (not isinstance(x, (str, pd.core.series.Series, np.ndarray))) or (not isinstance(y, (str, pd.core.series.Series, np.ndarray))):
        raise Exception("x and y must be either lists, pandas series or numpy arrays. x can be string when dataset is provided seperately")
    if (isinstance(x, (pd.core.series.Series, np.ndarray)) and (len(x.shape) != 1)) or ((isinstance(y, (pd.core.series.Series, np.ndarray))) and (len(y.shape) != 1)):
        raise Exception("x and y must have a single dimension")
    if (isinstance(x_intervals, (int)) and (x_intervals < 2)) or (isinstance(x_intervals, (list, np.ndarray)) and (len(x_intervals) < 2)):
        raise Exception("there must be at least two intervals to plot")
    if not np.isin(y.dtype, [int, float, 'int8', 'int16', 'int32', 'float16', 'float32']):
        raise Exception("y dimension must be a list, pandas series or numpy array of integers or floats")
    if max(y) == min(y):
        raise Exception("y dimension must have at least two values")
    elif len(np.unique(y)) == 2 and ((max(y) != 1) or (min(y) != 0)):
        raise Exception("y dimension if has two values must have a max of exactly 1 and min of exactly zero")
    elif len(np.unique(y)) > 2 and ((max(y) <= 1) or (min(y) >= 0)):
        raise Exception("y dimension if has more than two values must have range between between 0-1")
    x_use_continuous_bins = (model is not None) and (isinstance(x_intervals, (list, np.ndarray)))
    x, x_bins = discretize(x, x_intervals, use_quartiles, x_use_continuous_bins)
    x_range = [*range(len(x_bins))]
    plot_df = pd.DataFrame({'x':x_range})
    if (model is not None) and (X_df is not None) and (x_col is not None):
        preds = model.predict(X_df).squeeze()
        if len(np.unique(preds)) <= 2:
            preds = model.predict_proba(X_df)[:,1]
        x_, _ = discretize(X_df[x_col], x_intervals, use_quartiles, x_use_continuous_bins)
        xy_df = pd.DataFrame({'x':x_, 'y':preds})
    else:
        xy_df = pd.DataFrame({'x':x,'y':y})
    probs_df = xy_df.groupby(['x']).mean().reset_index()
    probs_df = pd.merge(plot_df, probs_df, how='left', on='x').fillna(0)
    
    sns.set()
    x_bin_cnt = len(x_bins)
    l_width = 0.933
    r_width = 0.05
    w, h = figsize
    wp = (w-l_width-r_width)/9.27356902357
    xh_margin = ((wp-(x_margin*2))/(x_bin_cnt*2))+x_margin
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=figsize,\
                                   gridspec_kw={'height_ratios': [3, 1]})
    if title is not None:
        fig.suptitle(title, fontsize=21)
        plt.subplots_adjust(top = 0.92, bottom=0.01, hspace=0.001, wspace=0.001)
    else:
        plt.subplots_adjust(top = 0.99, bottom=0.01, hspace=0.001, wspace=0.001)
    ax0.minorticks_on()
    sns.lineplot(data=probs_df, x='x', y='y', ax=ax0)
    ax0.set_ylabel('Probability', fontsize=10)
    ax0.set_xlabel('')
    ax0.grid(b=True, axis='x', which='minor', color='w', linestyle=':')
    #ax0.set_xticks([], [])
    ax0.margins(x=xh_margin)
    if mean_line:
        ax0.axhline(y=xy_df.y.mean(), c='red', linestyle='dashed', label="mean")
        ax0.legend()
    sns.histplot(xy_df, x="x", stat='probability', bins=np.arange(x_bin_cnt+1)-0.5, ax=ax1)
    ax1.set_ylabel('Observations', fontsize=10)
    ax1.set_xticklabels(xlabel, rotation = 45, ha="right",fontsize=7)
    ax1.set_xlabel(xlabel, fontsize=10)
    ax1.xaxis.set_major_locator(plticker.MultipleLocator(base=1.0))
    ax1.set_xticklabels(['']+list(x_bins))
    ax1.margins(x=x_margin)
    plt.show()

def discretize(v, v_intervals, use_quartiles=False, use_continuous_bins=False):
    if isinstance(v, (pd.core.series.Series, np.ndarray)) and isinstance(v_intervals, (list, np.ndarray)) and len(np.unique(v)) != len(v_intervals):
        raise Exception("length of interval must match unique items in array")
        
    if isinstance(v, (str)) and isinstance(v_intervals, (list, np.ndarray)):
        #name of variable instead of array and list of intervals used
        if isinstance(v_intervals, list): v_intervals = np.array(v_intervals)
        return v, v_intervals
    
    if (np.isin(v.dtype, [int, float, 'int8', 'int16', 'int32', 'float16', 'float32'])) and (isinstance(v_intervals, (int))) and (len(np.unique(v)) >= v_intervals) and (max(v) > min(v)):
        #v is discretizable, otherwise assumed to be already discretized
        if use_continuous_bins:
            if use_quartiles:
                v, bins = pd.qcut(v, v_intervals, duplicates='drop', retbins=True, labels=True, precision=2)
            else:
                v, bins = pd.cut(v, v_intervals, duplicates='drop', retbins=True, labels=True, precision=2)
        else:
            if use_quartiles:
                v = pd.qcut(v, v_intervals, duplicates='drop', precision=2)
            else:
                v = pd.cut(v, v_intervals, duplicates='drop', precision=2)
        
    if np.isin(v.dtype, [object, 'category']):
        if not isinstance(v, (pd.core.series.Series)):
            v = pd.Series(v)
        bins = np.sort(np.unique(v)).astype(str)
        v = v.astype(str)
        bin_dict = {bins[i]:i for i in range(len(bins))} 
        v = v.replace(bin_dict)
    else:
        bins = np.unique(v)
        
    if isinstance(v_intervals, (list, np.ndarray)) and len(bins) == len(v_intervals):
        bins = v_intervals
                       
    return v, bins
```
Un grafico simile lo puoi fare con la libreria  pdpbox,inoltre la variabile non deve avere missing
```
from pdpbox import pdp, info_plots
import pdpbox 
import matplotlib.pyplot as plt
import pandas as pd

def unnamed_1_1_1_3_2( outTest):
    df = outTest\
        .select("label",'numero_mesi_erogazione_last_pp').toPandas()

    # ale plot
    #df = pd.DataFrame(data=boston['data'], columns=boston['feature_names'])
    fig, axes, summary_df = info_plots.target_plot(
        df=df, feature='numero_mesi_erogazione_last_pp', feature_name='numero_mesi_erogazione_last_pp', target='label')
    plt.tight_layout()
    plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231725321-430b8caa-84c6-4127-aa6b-d240967bf34d.png)

Questa è la probabilità media
Anche se i bims sono diversi è uguale a questo:
 
![image](https://user-images.githubusercontent.com/18244055/231725368-056bda24-98ec-42a0-b660-372b5c0794fb.png)

Possiamo fare un grafico separato tra 0 e 1 della variabile continua
```
import matplotlib.pyplot as plt
import seaborn as sns
def numeric_2(complete_2019_distinct_df):

    colonne =['tan_last_pp','n_mesi_residui_last_pp','label']
    df =complete_2019_distinct_df.select(*colonne).fillna(0).toPandas()

    colonne.remove('label') 
    rows, cols = len(colonne), 2 #numero di righe quante seono le variabili e numero di colonne 2
    fig, ax = plt.subplots(rows, cols,
                        sharex='row', 
                        sharey='col', figsize=(15,8))

    fig, axes = plt.subplots(nrows=1, ncols=2,figsize=(16, 4))
    ax = sns.distplot(df[df['label']==1].tan_last_pp, bins = 30, ax = axes[0], kde = False)
    ax.set_title('label =1')
    ax = sns.distplot(df[df['label']==0].n_tan_last_pp, bins = 30, ax = axes[1], kde = False)
    ax.set_title('label =0')
    fig.tight_layout() 
    plt.show()
    return None
```
![image](https://user-images.githubusercontent.com/18244055/231725746-395c3f46-09bb-477f-8f31-75cba5ac3112.png)

 
Puoi vedere che gli 1 sono più concentrati intorno a 6 di tan

**Relazione due variabili continue e variabile Target**
Un grafico che puoi fare è vedere come duve variabili interaggiscono con la variabile target:
```
import matplotlib.pyplot as plt
import seaborn as sns
def numeric_2_1_1(complete_2019_distinct_df):

    colonne =['tan_last_pp','n_mesi_residui_last_pp','label']
    df =complete_2019_distinct_df.select(*colonne).fillna(0).toPandas()

    colonne.remove('label') 
    rows, cols = len(colonne), 2 #numero di righe quante seono le variabili e numero di colonne 2
    fig, ax = plt.subplots(rows, cols,
                        sharex='row', 
                        sharey='col', figsize=(15,8))

    sns.lmplot(x='n_mesi_residui_last_pp', y='tan_last_pp', data=df, hue='label', fit_reg=False, palette='coolwarm', size=6, aspect=2)
    plt.title('tan_last_pp vs n_mesi_residui_last_pp')

    fig.tight_layout() 
    plt.show()
    return None
```
![image](https://user-images.githubusercontent.com/18244055/231727155-32245137-a812-442e-96b9-7ef9ad6a9487.png)

Non ti dice molto ,forse che gli 1 sono la maggior parte prima dei 120 della erogazione del prestito e poi che hai una maggiore concentrazione di 1 dopo un tan di 6 e minore di 11.

**Da quale variabile partire per analisi**
Un componente chiave nel flusso di lavoro di modellazione consiste nell'esplorare la relazione tra potenziali predittori e la variabile di target. Per capire da quale variabile iniziare ho diverismi metodi:
* Correlazione tra variabili con variabile target 
* Feature importance & Shap feature importance
* Grafici con variabile target

**Correlazione tra variabili con variabile target**
La prima cosa che ho fatto è inputare i missing  ed eliminare le variabili che presentano più del 60% di missing
```
def per_analisi(complete_2019_distinct_df):
    df = complete_2019_distinct_df
    
    threshold = 0.60
    result = df.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns if c not in('label','customer_key')]).toPandas().T.reset_index()
    result.columns = ['Variabili', 'count']
    countNull =spark.createDataFrame(result)

    
    count_ = df.count() 
    percent  = countNull\
                  .withColumn('count_righe',F.lit(count_))\
                  .withColumn('perc',(F.col('count')/count_))
    listdrop = percent.filter(F.col('perc')>threshold).rdd.map(lambda row : row[0]).collect()
    print(listdrop)
    df = df.drop(* listdrop)
    
    def get_imputer(df):
        from pyspark.ml.feature import Imputer
        float_cols = [col for col,col_type in df.dtypes if col_type  in ['int','double','float']]
        imputer = Imputer(inputCols=float_cols, \
            outputCols=[f'{f}_imputer' for f in float_cols]).setStrategy("median")
        out_df = imputer.fit(df).transform(df)
        return out_df 

    df = get_imputer(df)   
    string_cols = [col for col,col_type in df.dtypes if col_type == 'string']
    var_inputate = [col for col,col_type in df.dtypes if '_imputer' in col]
    df = df.select(['label'] + string_cols + var_inputate)
    return df.drop('customer_key','dt_riferimento','modello_di_riferimento','ndg_sige_ptf_tp','hh_key','privacy_profilazione')
```
    
**Importante**: Inputer di pyspark va in errore se hai delle variabili che sono completamente a missing.Quindi devi prima escludere eventuali variabili con soli missing.

Adesso ho fatto un one-ho-encoding delle variabili categoriche
```
def per_analisi_due(per_analisi):
    # variabili categoriche

    from pyspark.ml.feature import OneHotEncoder, StringIndexer
    from pyspark.ml import Pipeline
    from pyspark.sql.types import FloatType, IntegerType
    from pyspark.sql.functions import lit, udf
    fd = per_analisi.drop('stato_di_nascita')
    categories = [col for col,col_type in fd.dtypes if col_type == 'string']
    for cat in categories:
        fd = fd.withColumn(cat, F.regexp_replace(F.col(cat), "\\s+", "_"))
        ss = StringIndexer(inputCol=cat,outputCol=f'{cat}_idx')
        # need to save the indexer model object for indexing label info to be used later
        ss_fit = ss.fit(fd)
        ff = ss_fit.transform(fd)
        oe = OneHotEncoder(inputCols=[f'{cat}_idx'],outputCols=[f'{cat}_idx_vec'])
        oe_fit = oe.fit(ff)
        fe = oe_fit.transform(ff)

        ith = udf(lambda v, i: float(v[i]), FloatType())
        fd = fe
        for sidx, oe_col in zip([ss_fit], oe.getOutputCols()):
        # iterate over string values and ignore the last one
            for ii, val in list(enumerate(sidx.labels))[:-1]:
                fd = fd.withColumn(sidx.getInputCol() + '_' + val,ith(oe_col, lit(ii)).astype(IntegerType()))\
                       
        fd = fd.drop(f'{cat}_idx',f'{cat}_idx_vec')               

    return fd.drop(* categories)
```
Ed in fine calcolato la correlazione di spearmn su tutte le colonne, Importante devi mettere la colonna label per ultima nel dataframes ,come ultima colonna altrimenti non ti resituisce giusto il dataframes con le correlazioni.
```
import pandas as pd
import scipy 
import numpy as np
import scipy.stats as t
def corr_feature(per_analisi_due):
    df = per_analisi_due.limit(300000).toPandas()
    # devo mettere la variabile target per ultima altrimenti non ti restituisce giusto il dataframes della correlazione
    mid = df['label']
    df.drop(labels=['label'], axis=1, inplace = True)
    df.insert(len(df.columns), 'label', mid) 
    spearman,spearman_p_value = scipy.stats.spearmanr(df.drop('label', axis =1), df.label)
    spearman = pd.DataFrame(spearman.reshape(-1,len(df.columns)), columns=df.columns, index=df.columns)
    aa = spearman['label'].reset_index()
    aa.columns = ['variabili','correlazione']
    return spark.createDataFrame(aa
                      # np.absolute
    )
```
Come vedi ho dovuto farlo su un campio di 300.000 altrimenti mi andava in errore


# Creazione Nuovi Variabili da variabili esistenti

Importante :Vedi la parte del LDA
4  Additional Feature Engineering: Feature transformation
  4.1  [Polynomial Features](http://scikit-learn.org/stable/modules/preprocessing.html#generating-polynomial-features) – Create Degree 3 of some Features
  4.2  Defining Categorical Data as Category
  4.3  Box cox transformation of highly skewed features
  4.4  Compressing Data via Dimensionality Reduction
  4.4.1  PCA
  4.4.2  Linear Discriminant Analysis (LDA)
  4.4.3  Nonlinear dimensionality reduction via kernel principal component analysis
  4.5  Feature Selection into the Pipeline

La trasformazione delle funzionalità (FT) si riferisce alla famiglia di algoritmi che creano nuove funzionalità utilizzando le funzionalità esistenti. Queste nuove caratteristiche potrebbero non avere la stessa interpretazione delle caratteristiche originali, ma potrebbero avere un potere discriminatorio maggiore in uno spazio diverso rispetto allo spazio originale. Questo può essere utilizzato anche per la riduzione delle caratteristiche. FT può avvenire in molti modi, da combinazioni semplici/lineari di caratteristiche originali o utilizzando funzioni non lineari. Alcune tecniche comuni per FT sono:

Scaling o normalizzazione delle features (ad es.: StandardScaler, RobustScaler e MinMaxScaler)
* Analisi delle componenti di principali
* Random Project
* Reti neurali
* SVM trasforma anche le funzionalità internamente.
* Trasformare le caratteristiche categoriali in numeriche.

**[Polynomial Features](http://scikit-learn.org/stable/modules/preprocessing.html#generating-polynomial-features) – Create Degree 3 of some Features**

Spesso è utile aggiungere complessità al modello considerando le caratteristiche non lineari dei dati di input. Un metodo semplice e comune da utilizzare sono le caratteristiche polinomiali, che possono ottenere i termini di interazione e di ordine superiore delle caratteristiche.

```
pf = PolynomialFeatures(degree=2, interaction_only=False, include_bias=False)
res = pf.fit_transform(data[['Pclass', 'passenger_fare']])

display(pd.DataFrame(pf.powers_, columns=['Pclass', 'passenger_fare']))
del res 

# We can contact the new res with data, but we need treat the items without interactions and power, 
# or if is few features it can generate and incorporate to data manually.
data['Pclass^2'] = data.Pclass**2
data['Plcass_X_p_fare'] = data.Pclass * data.passenger_fare
data['p_fare^2'] = data.passenger_fare**2

cols = cols.insert(33, 'Pclass^2')
cols = cols.insert(34, 'Plcass_X_p_fare')
cols = cols.insert(35, 'p_fare^2')

bcols.add('Pclass^2')
bcols.add('Plcass_X_p_fare')
bcols.add('p_fare^2')

scale = StandardScaler(with_std=False)
df = pd.DataFrame(scale.fit_transform(data.loc[data.Survived>=0, cols]), columns= cols)
```
![image](https://user-images.githubusercontent.com/18244055/231749821-7fc00698-c182-4a99-8e28-febe66105743.png)

 
**Defining Categorical Data as Category**

Affinché i modelli non facciano un uso improprio di caratteristiche trasformate in numeri e applichino solo calcoli relativi al categoriale, dobbiamo trasformare la loro tipologia in tipo categoria 
```

    data.Pclass = data.Pclass.astype('category')
    data.genre = data.genre.astype('category')
    data.distinction_in_tikect_Low = data.distinction_in_tikect_Low.astype('category')
    data.distinction_in_tikect_PC = data.distinction_in_tikect_PC.astype('category')
    data.distinction_in_tikect_Others = data.distinction_in_tikect_Others.astype('category')
    data.Cabin_Letter_B = data.Cabin_Letter_B.astype('category')
    data.Cabin_Letter_C = data.Cabin_Letter_C.astype('category')
    data.Cabin_Letter_D = data.Cabin_Letter_D.astype('category')
    data.Cabin_Letter_E = data.Cabin_Letter_E.astype('category')
    data.Cabin_Letter_F = data.Cabin_Letter_F.astype('category')
    data.Cabin_Letter_G = data.Cabin_Letter_G.astype('category')
    data.Embarked_C = data.Embarked_C.astype('category')
    data.Embarked_S = data.Embarked_S.astype('category')
    data.Embarked_Q = data.Embarked_Q.astype('category')
    data.Personal_Titles_Royalty = data.Personal_Titles_Royalty.astype('category')
    data.Personal_Titles_Technical = data.Personal_Titles_Technical.astype('category')
    data.Personal_Titles_Kid = data.Personal_Titles_Kid.astype('category')
    data.Personal_Titles_Mrs = data.Personal_Titles_Mrs.astype('category')
    data.Personal_Titles_Mr = data.Personal_Titles_Mr.astype('category')
    data.Personal_Titles_Miss = data.Personal_Titles_Miss.astype('category')
    data.Without_Age = data.Without_Age.astype('category')
    data.distinction_in_name = data.distinction_in_name.astype('category')
    data.parents = data.parents.astype('category')
    data.relatives = data.relatives.astype('category')
    data.sons = data.sons.astype('category')
    data.companions = data.companions.astype('category')
    data.surname_Alone = data.surname_Alone.astype('category')
    data.surname_Baclini = data.surname_Baclini.astype('category')
    data.surname_Carter = data.surname_Carter.astype('category')
    data.surname_Richards = data.surname_Richards.astype('category')
    data.surname_Harper = data.surname_Harper.astype('category')
    data.surname_Beckwith = data.surname_Beckwith.astype('category')
    data.surname_Goldenberg = data.surname_Goldenberg.astype('category')
    data.surname_Moor = data.surname_Moor.astype('category')
    data.surname_Chambers = data.surname_Chambers.astype('category')
    data.surname_Hamalainen = data.surname_Hamalainen.astype('category')
    data.surname_Dick = data.surname_Dick.astype('category')
    data.surname_Taylor = data.surname_Taylor.astype('category')
    data.surname_Doling = data.surname_Doling.astype('category')
    data.surname_Gordon = data.surname_Gordon.astype('category')
    data.surname_Beane = data.surname_Beane.astype('category')
    data.surname_Hippach = data.surname_Hippach.astype('category')
    data.surname_Bishop = data.surname_Bishop.astype('category')
    data.surname_Mellinger = data.surname_Mellinger.astype('category')
    data.surname_Yarred = data.surname_Yarred.astype('category')
```


**Box cox transformation of highly skewed features**

Una trasformazione di Box Cox è un modo per trasformare variabili dipendenti non normali in una forma normale.

Perché è importante?

Distorsioni del modello e interazioni spurie: se si esegue una regressione o qualsiasi modellazione statistica, questo comportamento asimmetrico può portare a una distorsione nel modello. Se un fattore ha un effetto significativo sulla media, poiché la variabilità è molto maggiore, molti fattori sembreranno avere un effetto più forte quando la media è maggiore. Ciò non è dovuto, tuttavia, a un vero effetto fattoriale, ma piuttosto a una maggiore quantità di variabilità che influisce su tutte le stime dell'effetto fattoriale quando la media aumenta. Ciò genererà probabilmente interazioni spurie dovute a una variazione non costante, risultando in un modello molto complesso con molte interazioni spurie e irrealistiche.
La normalità è un presupposto importante per molte tecniche statistiche: come le carte di controllo degli individui, l'analisi Cp/Cpk, i test t e l'analisi della varianza (ANOVA). Un sostanziale allontanamento dalla normalità influenzerà le tue stime di capacità.
Una soluzione a questo è trasformare i tuoi dati in normalità utilizzando una trasformazione Box-Cox significa che sei in grado di eseguire un numero più ampio di test.

Al centro della trasformazione di Box Cox c'è un esponente, lambda (λ), che varia da -5 a 5. Vengono considerati tutti i valori di λ e viene selezionato il valore ottimale per i dati; Il "valore ottimale" è quello che risulta nella migliore approssimazione di una curva di distribuzione normale. La trasformazione di Y ha la forma:

![image](https://user-images.githubusercontent.com/18244055/231749921-ac222801-b1a0-4738-9e6f-ee49888f8193.png)
 

L'implementazione di scipy è proseguita con questa formula, quindi è necessario prima prendersi cura dei valori negativi se lo si ha. Una tecnica comune per la gestione dei valori negativi consiste nell'aggiungere un valore costante ai dati prima di applicare la trasformazione del log. La trasformazione è quindi log(Y+a) dove a è la costante. Ad alcune persone piace scegliere a in modo che min(Y+a) sia un numero positivo molto piccolo (come 0,001). Altri scelgono a in modo che min(Y+a) = 1. Per l'ultima scelta, puoi mostrare che a = b – min(Y), dove b è un numero piccolo o è 1.

Questo test funziona solo con dati positivi. Tuttavia, Box e Cox hanno proposto una seconda formula che può essere utilizzata per valori y negativi, non implementata in scipy:

 
![image](https://user-images.githubusercontent.com/18244055/231749945-11ae3810-f1da-48a8-bb2d-03b32171fe3f.png)


La formula è ingannevolmente semplice. Testare manualmente tutti i valori possibili è inutilmente laborioso.

Trasformazioni comuni di Box-Cox:

 
![image](https://user-images.githubusercontent.com/18244055/231749974-a28c2e6c-d5c4-44e2-989c-c2937d4a7149.png)


(*)Nota: la trasformazione per zero è log(0), altrimenti tutti i dati si trasformerebbero in Y**0 = 1.
La trasformazione non funziona sempre bene, quindi assicurati di controllare i tuoi dati dopo la trasformazione con un normale diagramma di probabilità o se lo skew è ridotto, tendendo a zero.
```
numeric_features = list(data.loc[:, cols].dtypes[data.dtypes != "category"].index)

# non_relative is skwed and have negatives values, so we need adding 6 as a shift parameter.
data['non_relatives_shift'] = data.non_relatives + 6
numeric_features.remove('non_relatives')
numeric_features.append('non_relatives_shift')

skewed_features = data[numeric_features].apply(lambda x : skew (x.dropna())).sort_values(ascending=False)

#compute skewness
skewness = pd.DataFrame({'Skew' :skewed_features})   

# Get only higest skewed features
skewness = skewness[abs(skewness) > 0.7]
skewness = skewness.dropna()
print ("There are {} higest skewed numerical features to box cox transform".format(skewness.shape[0]))

l_opt = {}

#df = pd.DataFrame()    
for feat in skewness.index:
    #df[feat] = boxcox1p(data[feat], l_opt[feat])
    #data[feat] = boxcox1p(data[feat], l_opt[feat])
    data[feat], l_opt[feat] = boxcox((data[feat]+1))

#skewed_features2 = df.apply(lambda x : skew (x.dropna())).sort_values(ascending=False)
skewed_features2 = data[skewness.index].apply(lambda x : skew (x.dropna())).sort_values(ascending=False)

#compute skewness
skewness2 = pd.DataFrame({'New Skew' :skewed_features2})   
display(pd.concat([skewness, skewness2], axis=1).sort_values(by=['Skew'], ascending=False))
```
 
![image](https://user-images.githubusercontent.com/18244055/231751743-726da328-58c5-4ffb-a821-3b5604e70d0a.png)


Come puoi vedere, all'inizio siamo stati in grado di portare i valori numerici più vicini alla normalità. Diamo un'occhiata al test QQ di queste features.
```
def QQ_plot(data, measure):
        fig = plt.figure(figsize=(12,4))

        #Get the fitted parameters used by the function
        (mu, sigma) = norm.fit(data)

        #Kernel Density plot
        fig1 = fig.add_subplot(121)
        sns.distplot(data, fit=norm)
        fig1.set_title(measure + ' Distribution ( mu = {:.2f} and sigma = {:.2f} )'.format(mu, sigma), loc='center')
        fig1.set_xlabel(measure)
        fig1.set_ylabel('Frequency')

        #QQ plot
        fig2 = fig.add_subplot(122)
        res = probplot(data, plot=fig2)
        fig2.set_title(measure + ' Probability Plot (skewness: {:.6f} and kurtosis: {:.6f} )'.\
                       format(data.skew(), data.kurt()), loc='center')

        plt.tight_layout()
        plt.show()
        
for feat in skewness.index:
    QQ_plot(data[feat], ('Boxcox1p of {}'.format(feat)))
```
![image](https://user-images.githubusercontent.com/18244055/231751828-a1a78ba1-2da4-4845-b8d0-1c9737517e4f.png)
 
![image](https://user-images.githubusercontent.com/18244055/231751917-43ff82b3-2b07-43a5-8193-7eaf860c3c3d.png)
 
![image](https://user-images.githubusercontent.com/18244055/231751898-1a2f1086-9b5e-45a8-ac61-8fde4564c410.png)

![image](https://user-images.githubusercontent.com/18244055/231751880-398e630f-4469-4ca5-85b7-6849d327e659.png)


**Compressing Data via Dimensionality Reduction**

PCA

L'analisi delle componenti principali (PCA) è una procedura statistica che utilizza una trasformazione ortogonale per convertire un insieme di osservazioni di variabili possibilmente correlate in un insieme di valori di variabili linearmente non correlate chiamate componenti principali. Se ci sono n osservazioni con p variabili, allora il numero di componenti principali distinte è min(n-1,p). Questa trasformazione è definita in modo tale che la prima componente principale abbia la più grande varianza possibile, e ciascuna componente successiva a sua volta abbia la più alta varianza possibile sotto il vincolo di essere ortogonale alle componenti precedenti. I vettori risultanti sono un insieme di basi ortogonali non correlato. PCA è sensibile al ridimensionamento relativo delle variabili originali.
![image](https://user-images.githubusercontent.com/18244055/231751997-749da1c5-e9aa-440c-b95d-ce9f6de1eade.png)

 
Vediamo come PCA può ridurre la dimensionalità del nostro set di dati con un minimo di perdita di informazioni:
```
    pca_all = PCA(random_state=101, whiten=True).fit(df)
    my_color=y_train.astype('category').cat.codes
    # Store results of PCA in a data frame
    result=pd.DataFrame(pca_all.transform(df), columns=['PCA%i' % i for i in range(df.shape[1])], index=df.index)
    # Plot initialisation
    fig = plt.figure(figsize=(10,10))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(result['PCA0'], result['PCA1'], result['PCA2'], c=my_color, cmap="Set2_r", s=60)
    # make simple, bare axis lines through space:
    xAxisLine = ((min(result['PCA0']), max(result['PCA0'])), (0, 0), (0,0))
    ax.plot(xAxisLine[0], xAxisLine[1], xAxisLine[2], 'r')
    yAxisLine = ((0, 0), (min(result['PCA1']), max(result['PCA1'])), (0,0))
    ax.plot(yAxisLine[0], yAxisLine[1], yAxisLine[2], 'r')
    zAxisLine = ((0, 0), (0,0), (min(result['PCA2']), max(result['PCA2'])))
    ax.plot(zAxisLine[0], zAxisLine[1], zAxisLine[2], 'r')
    # label the axes
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title("PCA on the Titanic data set")
    plt.show()
    X_train , X_test, y, y_test = train_test_split(df , y_train, test_size=0.3, random_state=0)
    lr = LogisticRegression(class_weight='balanced', random_state=101)
    lr = lr.fit(X_train, y)
    print('LR Training Accuracy: {:2.2%}'.format(accuracy_score(y, lr.predict(X_train))))
    y_pred = lr.predict(X_test)
    print('LR Accuracy: {:2.2%}'.format(accuracy_score(y_test, y_pred)))
    print('_' * 40)
    print('\nApply PCA:\n')
    AccPca = pd.DataFrame(columns=['Components', 'Var_ratio', 'Train_Acc', 'Test_Acc'])
    for componets in np.arange(1, df.shape[1]):
        variance_ratio = sum(pca_all.explained_variance_ratio_[:componets])*100
        pca = PCA(n_components=componets, random_state=101, whiten=True)
        X_train_pca = pca.fit_transform(X_train)
        Components = X_train_pca.shape[1]
        lr = LogisticRegression(class_weight='balanced', random_state=101)
        lr = lr.fit(X_train_pca, y)
        Training_Accuracy = accuracy_score(y, lr.predict(X_train_pca))
        X_test_pca = pca.transform(X_test)
        y_pred = lr.predict(X_test_pca)
        Test_Accuracy = accuracy_score(y_test, y_pred)
        AccPca = AccPca.append(pd.DataFrame([(Components, variance_ratio, Training_Accuracy, Test_Accuracy)],
                                            columns=['Components', 'Var_ratio', 'Train_Acc', 'Test_Acc']))#], axis=0)

    AccPca.set_index('Components', inplace=True)
    display(AccPca.sort_values(by='Test_Acc', ascending=False))
```
![image](https://user-images.githubusercontent.com/18244055/231752050-13b04ade-9b19-47a8-bcd0-9e2552eeb2a3.png)
![image](https://user-images.githubusercontent.com/18244055/231752064-aaf2bb6b-379b-4869-acb6-0434bb29e10c.png)

 


 

In tal caso, sebbene possiamo vedere una certa separazione nei piani, puoi vedere che perdiamo troppe informazioni se consideriamo solo i primi 3 PCA e possiamo ottenere la migliore precisione del test da 22 componenti.



**Linear Discriminant Analysis (LDA)**

Come tecnica di riduzione della dimensionalità supervisionata per massimizzare la separabilità delle classi. LDA può essere utilizzata come tecnica per l'estrazione di caratteristiche per aumentare l'efficienza computazionale e ridurre il grado di overfitting dovuto alla maledizione della dimensionalità nei modelli non regolarizzati.

Quindi, l'obiettivo è trovare il sottospazio delle caratteristiche che ottimizzi la separabilità delle classi.
![image](https://user-images.githubusercontent.com/18244055/231752109-033c9bf4-15dd-4d70-9faf-15f0e76b1293.png)


Tuttavia, anche se una o più di queste ipotesi sono leggermente violate, LDA per la riduzione della dimensionalità può comunque funzionare ragionevolmente bene.
```
    X_train , X_test, y, y_test = train_test_split(df , y_train, test_size=0.3, random_state=0)
    lr = LogisticRegression(class_weight='balanced', random_state=101)
    lr = lr.fit(X_train, y)
    print('LR Training Accuracy: {:2.2%}'.format(accuracy_score(y, lr.predict(X_train))))
    y_pred = lr.predict(X_test)
    print('LR Accuracy: {:2.2%}'.format(accuracy_score(y_test, y_pred)))
    print('_' * 40)
    print('\nApply LDA:\n')
    lda = LDA(store_covariance=True)
    X_train_lda = lda.fit_transform(X_train, y)
    #X_train_lda = pd.DataFrame(X_train_lda)
    print('Number of features after LDA:',X_train_lda.shape[1])
    lr = LogisticRegression(class_weight='balanced', random_state=101)
    lr = lr.fit(X_train_lda, y)
    print('LR Training Accuracy With LDA: {:2.2%}'.format(accuracy_score(y, lr.predict(X_train_lda))))
    X_test_lda = lda.transform(X_test)
    y_pred = lr.predict(X_test_lda)
    print('LR Test Accuracy With LDA: {:2.2%}'.format(accuracy_score(y_test, y_pred)))
    fig = plt.figure(figsize=(20,5))
    fig.add_subplot(121)
    plt.scatter(X_train_lda[y==0, 0], np.zeros((len(X_train_lda[y==0, 0]),1)), color='red', alpha=0.1)
    plt.scatter(X_train_lda[y==1, 0], np.zeros((len(X_train_lda[y==1, 0]),1)), color='blue', alpha=0.1)
    plt.title('LDA on Training Data Set')
    plt.xlabel('LDA')
    fig.add_subplot(122)
    plt.scatter(X_test_lda[y_test==0, 0], np.zeros((len(X_test_lda[y_test==0, 0]),1)), color='red', alpha=0.1)
    plt.scatter(X_test_lda[y_test==1, 0], np.zeros((len(X_test_lda[y_test==1, 0]),1)), color='blue', alpha=0.1)
    plt.title('LDA on Test Data Set')
    plt.xlabel('LDA')
    plt.show()

 ```
![image](https://user-images.githubusercontent.com/18244055/231752160-b12dc782-57bf-4ddb-826d-2125a06c0edd.png)

Come puoi vedere, abbiamo una migliore precisione sull'allenamento dopo LDA, ma con overfitting, sicuramente senza convalida incrociata.

Se non considero i cognomi inferiori a 0,06 di correlazione con i sopravvissuti, possiamo ottenere praticamente gli stessi risultati dopo LDA, con una perdita solo dello 0,48% in allenamento e dello 0,38% al test, ma riduciamo la differenza dello 0,10%.

LDA restituisce un totale di componenti uguale al numero di classe meno 1, o meno se si definisce n_components minore del numero di classi. Poiché il nostro caso è la classificazione binaria, abbiamo solo una colonna dopo aver applicato l'LDA.

Poiché possiamo avere un'altra visualizzazione, un piccolo trucco per avere due componenti come ritorno è quello di adattare alcune righe a X con un non comune nelle loro osservazioni di addestramento, in quel caso con -0.1 per esempio, e lo stesso numero di righe con - da 1 a y. Vediamolo:
```
    X_train , X_test, y, y_test = train_test_split(df , y_train, test_size=0.3, random_state=0)

    X_train = X_train.append(pd.DataFrame(-np.ones((20,len(cols)))/10, columns = X_train.columns), ignore_index=True)
    y = y.append(pd.Series(-np.ones((20))), ignore_index=True)

    lr = LogisticRegression(class_weight='balanced', random_state=101)
    lr = lr.fit(X_train, y)

    print('Artficial training %d observations' % X_train.Age[y==-1].count())
    print('LR Training Accuracy: {:2.2%}'.format(accuracy_score(y, lr.predict(X_train))))
    y_pred = lr.predict(X_test)
    print('LR Accuracy: {:2.2%}'.format(accuracy_score(y_test, y_pred)))

    print('_' * 40)
    print('\nApply LDA:\n')
    lda = LDA(store_covariance=True)
    X_train_lda = lda.fit_transform(X_train, y)

    print('Number of features after LDA:',X_train_lda.shape[1])
    print('Number test observations predit as -1:', len(X_test_lda[y_test==-1, :]))
    lr = LogisticRegression(class_weight='balanced', random_state=101)
    lr = lr.fit(X_train_lda, y)
    print('LR Training Accuracy With LDA: {:2.2%}'.format(accuracy_score(y, lr.predict(X_train_lda))))
    X_test_lda = lda.transform(X_test)
    y_pred = lr.predict(X_test_lda)
    print('LR Test Accuracy With LDA: {:2.2%}'.format(accuracy_score(y_test, y_pred)))

    fig = plt.figure(figsize=(20,5))
    fig.add_subplot(121)
    plt.scatter(x=X_train_lda[y==0, 0], y=X_train_lda[y==0, 1], color='red', alpha=0.1)
    plt.scatter(x=X_train_lda[y==1, 0], y=X_train_lda[y==1, 1], color='blue', alpha=0.1)
    plt.title('LDA on Training Data Set')
    plt.xlabel('LDA 1')
    plt.ylabel('LDA 2')

    fig.add_subplot(122)
    plt.scatter(x=X_test_lda[y_test==0, 0], y=X_test_lda[y_test==0, 1], color='red', alpha=0.1)
    plt.scatter(x=X_test_lda[y_test==1, 0], y=X_test_lda[y_test==1, 1], color='blue', alpha=0.1)
    plt.title('LDA on Test Data Set')
    plt.xlabel('LDA 1')
    plt.ylabel('LDA 2')

    plt.show()
```
 
![image](https://user-images.githubusercontent.com/18244055/231752225-cc04fdec-ab9c-4d97-96c2-c0faaf9eeecf.png)


**Nonlinear dimensionality reduction via kernel principal component analysis**

Molti algoritmi di apprendimento automatico fanno ipotesi sulla separabilità lineare dei dati di input. Se abbiamo a che fare con problemi non lineari, che è più comune nei casi reali, le tecniche di trasformazione lineare per la riduzione della dimensionalità come PCA e LDA, potrebbero non essere la scelta migliore. Utilizzo del kernel PCA per trasformare i dati non lineari in un nuovo sottospazio di dimensioni inferiori adatto per classificatori lineari.

In che modo, con il kernel PCA eseguiamo una mappatura non lineare che trasforma i dati in uno spazio a dimensione superiore e utilizziamo PCA standard in questo spazio a dimensione superiore per proiettare i dati in uno spazio a dimensione inferiore dove i campioni possono essere separati da un classificatore lineare. Tuttavia, uno svantaggio di questo approccio è che è molto costoso dal punto di vista computazionale.

Usando il trucco del kernel, possiamo calcolare la somiglianza tra due vettori di caratteristiche ad alta dimensione nello spazio delle caratteristiche originale. In altre parole, ciò che otteniamo dopo il kernel PCA sono i campioni già proiettati sui rispettivi componenti.

I kernel più comunemente usati
* The polynomial kernel.
* The hyperbolic tangent (sigmoid) kernel.
* The Radial Basis Function (RBF) or Gaussian kernel.

Scikit-learn implementa una classe PCA del kernel e implementa anche manifold, una classe con tecniche avanzate per la riduzione della dimensionalità non lineare.

Some important parameters:

* n_components : int, default=None. Number of components. If None, all non-zero components are kept.
* eigen_solver : string [‘auto’|’dense’|’arpack’], default=’auto'</p> .Select eigensolver to use. If n_components is much less than the number of training samples, arpack may be more efficient than the dense eigensolver.
* kernel : “linear” | “poly” | “rbf” | “sigmoid” | “cosine” | “precomputed”. Kernel. Default=”linear”.
* gamma : float, default=1/n_features. Kernel coefficient for rbf, poly and sigmoid kernels. Ignored by other kernels.
* degree : int, default=3. Degree for poly kernels. Ignored by other kernels.
* coef0 : float, default=1. Independent term in poly and sigmoid kernels. Ignored by other kernels.
Iniziamo e vediamo se il kernel PCA può aiutare con i nostri dati:
```
    n_components = 3
    kernel = 'linear' 
    degree = 3
    gamma = 1/df.shape[0]

    kpca = KernelPCA(n_components = n_components, degree = degree, random_state = 101, #gamma = gamma,
                    kernel = kernel, eigen_solver='arpack')
    X_kpca = kpca.fit_transform(df)

    # Plot first two KPCA components
    fig = plt.figure(figsize=(20,6))
    ax  = fig.add_subplot(121)
    plt.scatter(x = X_kpca[y_train==0, 0], y = X_kpca[y_train==0, 1], color='red', marker='^', alpha=0.5)
    plt.scatter(x = X_kpca[y_train==1, 0], y = X_kpca[y_train==1, 1], color='blue', marker='o', alpha=0.5)
    ax.set_xlabel("KPCA_0")
    ax.set_ylabel("KPCA_1")
    ax.set_title("Plot of first 2 KPCA Components on the Titanic data set")

    my_color=y_train.astype('category').cat.codes

    # Store results of PCA in a data frame
    result=pd.DataFrame(X_kpca, columns=['KPCA%i' % i for i in range(n_components)], index=df.index)

    # Plot initialisation
    ax = fig.add_subplot(122, projection='3d')
    ax.scatter(result['KPCA0'], result['KPCA1'], result['KPCA2'], c=my_color, cmap="Set2_r", s=60)
     
    # make simple, bare axis lines through space:
    xAxisLine = ((min(result['KPCA0']), max(result['KPCA0'])), (0, 0), (0,0))
    ax.plot(xAxisLine[0], xAxisLine[1], xAxisLine[2], 'r')
    yAxisLine = ((0, 0), (min(result['KPCA1']), max(result['KPCA1'])), (0,0))
    ax.plot(yAxisLine[0], yAxisLine[1], yAxisLine[2], 'r')
    zAxisLine = ((0, 0), (0,0), (min(result['KPCA2']), max(result['KPCA2'])))
    ax.plot(zAxisLine[0], zAxisLine[1], zAxisLine[2], 'r')
     
    # label the axes
    ax.set_xlabel("KPCA_0")
    ax.set_ylabel("KPCA_1")
    ax.set_zlabel("KPCA_2")
    ax.set_title("KPCA of 3 Components on the Titanic data set")
    plt.tight_layout(); plt.show()
    X_train , X_test, y, y_test = train_test_split(df , y_train, test_size=0.3, random_state=0)
    lr = LogisticRegression(class_weight='balanced', random_state=101)
    lr = lr.fit(X_train, y)
    print('\nLogistic Regression over data without transformation:\n' + '_' * 53 + '\n')
    print('LR Training Accuracy: {:2.2%}'.format(accuracy_score(y, lr.predict(X_train))))
    y_pred = lr.predict(X_test)
    print('LR Test Accuracy: {:2.2%}'.format(accuracy_score(y_test, y_pred)))
    print('\nApply KPCA:\n' + '_' * 53)
    kpca = KernelPCA(kernel = kernel, random_state = 101, degree = degree, eigen_solver='arpack', n_components = 23)
    X_train_kpca = kpca.fit_transform(X_train)
    print('Number of features after KPCA:', X_train_kpca.shape[1])
    lr = LogisticRegression(class_weight='balanced', random_state=101)
    lr = lr.fit(X_train_kpca, y)
    print('LR Training Accuracy: {:2.2%}'.format(accuracy_score(y, lr.predict(X_train_kpca))))
    X_test_kpca = kpca.transform(X_test)
    y_pred = lr.predict(X_test_kpca)
    print('LR Test Accuracy: {:2.2%}'.format(accuracy_score(y_test, y_pred)))
    
```

![image](https://user-images.githubusercontent.com/18244055/231752496-5f0c0176-b213-4e25-8a48-7aca5f30de89.png)

Sebbene l'algoritmo sia certamente esaustivo, poiché disponiamo di pochi dati, funziona molto bene, anche utilizzando un singolo core.

Quindi, invece di procedere con un'iperparametrizzazione tramite la ricerca della griglia, ho scelto di eseguire manualmente con alcune variazioni per vedere i grafici e i risultati sull'accuratezza. Lascio il miglior risultato che ho ottenuto, ma se vuoi puoi procedere con giocarlo e verificare tu stesso.

**Le mie conclusioni sono:**

Il liner solver non supera il PCA e non vediamo una grande differenza di precisione, se definiamo il numero di funzionalità a 23 e otteniamo lo stesso con 45.
Il poli risolutore degenera la nostra precisione.
Con il risolutore rbf abbiamo l'overfitting.
Con sigmoide o coseno l'accuratezza è la peggiore.
Pertanto, l'applicazione di trasformazioni non lineari a tutti questi dati potrebbe non essere la migliore ed è importante confrontarla con le prestazioni del modello. Inoltre, poiché potresti notare che queste trasformazioni sono soggette a iperparametrizzazione, non dovresti ignorarlo se il tuo caso ha costi computazionali

# Inserimento Variabili Categoriche nei modelli

Al momento ho solo due modelli che gestiscono le variabili categoriche sono :
* LightGBM
* CatBoost

XGBosst non gestisce le variabili categoriche.Inoltre se vuoi utilizzare molti altri algoritmi devi trasformarle
Nella parte in cui abbiamo visto le variabili categoriche,abbiamo visto solo alcuni metodi di trasformazione delle variabili categoriche e purtroppo non ancora disponibile in Foundry la libreria category_encoding
Importante: One-Hot encoding non funziona bene per i modelli basati su albero e per le features  a cardinalità elevata(che hanno molte modalità).

Vedremo:
* Trasformazioni Pyspark variabili categoriche
* Libreria category_encoding


**Trasformazioni Pyspark variabili categoriche**
Vedremo le trasformazioni delle variabili categoriche in Pyspark:
Hai due tipi di variabili categoriche:
* Categoriche ordinali
* Categoriche non ordinali

**Importante**:dato che devi applicare le stesse trasformazioni che fai al Training anche all’application, vedi documento Palantir – Salvataggio Pipeline Pyspark.

**Categoriche ordinali**

Le categoriche ordinali hanno un ordinamento, esempio il livello di scolarizzazione, in Pyspark si usa lo **StringIndexer**,però questo non da un ordine devo mapparlo.
Nel Car del modello del Compact ho la variabile titolo di studio:
![image](https://user-images.githubusercontent.com/18244055/231755919-65168ce9-7dee-4d95-972a-eee10fb25f68.png)

Faccio cosi mappo Altro con 1,Diploma con 2 e Laurea con 3 ,N.A con 0
```
from itertools import chain
simple_dict = {'N.A': 0, 'Altro':1, 'Diploma':2, 'Laurea':3}

mapping_expr = F.create_map([F.lit(x) for x in chain(*simple_dict.items())])
# mapping_expr è   Column<b'map(N.A, 0, Altro, 1, Diploma, 2, Laurea, 3)'>

df = df.withColumn('titolo_studio_mappato', mapping_expr[df['titolo_studio']])
```

![image](https://user-images.githubusercontent.com/18244055/231757245-e48c13fa-4bcc-4772-99dc-360ea05e627b.png)

Puoi usare per fare lo StringIndexer di Pyspark su molte colonne
```
def one(P99_Test_Renewal_202104):
    df = P99_Test_Renewal_202104
    from pyspark.ml.feature import OneHotEncoder, StringIndexer
    from pyspark.ml import Pipeline
    categoricalCols = ['occupazione','tipo_attivita']
    indexers = [StringIndexer(inputCol=c, outputCol="{0}_indexed".format(c)) for c in categoricalCols]
    pipeline = Pipeline(stages=indexers)
    df_r = pipeline.fit(df).transform(df)
    return df_r
```
ecco l’output:

![image](https://user-images.githubusercontent.com/18244055/231758067-59d311d7-2d8f-4c62-9df6-9380561cee15.png)

**Categoriche non ordinali**
La trasformazione che si fa di solito delle variabili categoriche è il one-hot-encoding.
```
def oneHot(P99_Test_Renewal_202104):
    from pyspark.ml.feature import OneHotEncoder, StringIndexer
    from pyspark.ml import Pipeline
    df = P99_Test_Renewal_202104
    categoricalCols = ['occupazione','tipo_attivita']
    #devi prima fare l'indexer
    indexers = [StringIndexer(inputCol=c, outputCol="{0}_indexed".format(c)) for c in categoricalCols]
    # dopo fai il hone Hot
    encoders = [ OneHotEncoder(inputCol=indexer.getOutputCol(),outputCol="{0}_encoded".format(indexer.getOutputCol()),dropLast=False) for indexer in indexers ]
    pipeline = Pipeline(stages=indexers + encoders)
    model=pipeline.fit(df)
    data = model.transform(df)
    return data
```
ecco l’output:
 
![image](https://user-images.githubusercontent.com/18244055/231758144-d5061cd6-73a9-4d78-bbfe-29c46df332e0.png)

Io però voglio avere  tutte le colonne one-hot-encoding per poter usare queste colonne in modelli non solo di Pyspark

Per una sola variabile categorica, solo occupazione
```
def unnamed_1(oneHot):
    from pyspark.ml.feature import OneHotEncoder, StringIndexer
    from pyspark.ml import Pipeline
    from pyspark.sql.types import FloatType, IntegerType
    from pyspark.sql.functions import lit, udf
    fd = oneHot
    fd = fd.withColumn('occupazione', F.regexp_replace(F.col("occupazione"), "\\s+", "_"))
    ss = StringIndexer(inputCol='occupazione',outputCol="c_idx")
    # need to save the indexer model object for indexing label info to be used later
    ss_fit = ss.fit(fd)
    ff = ss_fit.transform(fd)
    oe = OneHotEncoder(inputCols=["c_idx"],outputCols=["c_idx_vec"])
    oe_fit = oe.fit(ff)
    fe = oe_fit.transform(ff)

    ith = udf(lambda v, i: float(v[i]), FloatType())
    fx = fe
    for sidx, oe_col in zip([ss_fit], oe.getOutputCols()):
    # iterate over string values and ignore the last one
        for ii, val in list(enumerate(sidx.labels))[:-1]:
            fx = fx.withColumn(sidx.getInputCol() + '_' + val,ith(oe_col, lit(ii)).astype(IntegerType()))

    return fx

```
 
![image](https://user-images.githubusercontent.com/18244055/231759485-182a12cf-00cc-4434-a2b3-f60cf6122f76.png)

Se vuoi farlo per più colonne categoriche:
```
def unnamed_1(oneHot):
    from pyspark.ml.feature import OneHotEncoder, StringIndexer
    from pyspark.ml import Pipeline
    from pyspark.sql.types import FloatType, IntegerType
    from pyspark.sql.functions import lit, udf
    fd = oneHot
    categories =['occupazione' ,'tipo_attivita']
    for cat in categories:
        fd = fd.withColumn(cat, F.regexp_replace(F.col(cat), "\\s+", "_"))
        ss = StringIndexer(inputCol=cat,outputCol=f'{cat}_idx')
        # need to save the indexer model object for indexing label info to be used later
        ss_fit = ss.fit(fd)
        ff = ss_fit.transform(fd)
        oe = OneHotEncoder(inputCols=[f'{cat}_idx'],outputCols=[f'{cat}_idx_vec'])
        oe_fit = oe.fit(ff)
        fe = oe_fit.transform(ff)

        ith = udf(lambda v, i: float(v[i]), FloatType())
        fd = fe
        for sidx, oe_col in zip([ss_fit], oe.getOutputCols()):
        # iterate over string values and ignore the last one
            for ii, val in list(enumerate(sidx.labels))[:-1]:
                fd = fd.withColumn(sidx.getInputCol() + '_' + val,ith(oe_col, lit(ii)).astype(IntegerType()))\
                       
        fd = fd.drop(f'{cat}_idx',f'{cat}_idx_vec')               

    return fd
```

![image](https://user-images.githubusercontent.com/18244055/231759611-1f2f01eb-aa81-4549-ab4f-44a78b3639e4.png)


**Libreria category_encoders **
Al momento non è presente in Foundry ma haI molti metodi di trasformazione delle variabili categoriche.
Questa parte ti conviene farla sempre nel repository.Alla fine creati le variabili categoriche trasformate in numeriche e poi eliminale nel workbook.Visto che mi devo copiare una classe dove si trova la libreria.
Mi sono costruito una folder nella mia utenza UR00601 in Foundry:
 
![image](https://user-images.githubusercontent.com/18244055/231759690-b8f61372-ce86-4975-986d-3143b009be20.png)
 e un repository  
![image](https://user-images.githubusercontent.com/18244055/231759724-77d7329a-92c4-4edf-b7cf-c44fa78bd1ae.png)

Qui trovi il github dove ho preso tutta la classe:
https://github.com/scikit-learn-contrib/category_encoders
![image](https://user-images.githubusercontent.com/18244055/231759799-22ce808f-3844-41ce-9fc2-508d7edb5cdd.png)

Questi sono tutti i metodi non me li sono copiati tutti per adesso mi sono creato un .py 
![image](https://user-images.githubusercontent.com/18244055/231759918-f320b1ff-7781-4dac-880c-e629216ed211.png)

Adesso mi devo importare le librerie che utilizza category_encoding
```
import pandas as pd
import numpy as np
from scipy.sparse.csr import csr_matrix
from sklearn.base import BaseEstimator
from sklearn.base import BaseEstimator, TransformerMixin
import warnings
from sklearn.utils.random import check_random_state
import scipy
from scipy import optimize
from sklearn.utils.random import 
```
mi sono messo le libreire che mi servono in **meta.yaml**

![image](https://user-images.githubusercontent.com/18244055/231760046-a1b9b063-fa90-4b0f-a143-ca1d9a6a5c59.png)

Adesso ti devi creare una folder chiamata libreria in src in cui copi il file python contenenti leclassi
![image](https://user-images.githubusercontent.com/18244055/231760076-516ef769-1d17-41e0-a636-08866f852034.png)


Adesso sotto myproject-datasets richiami la classe che ti serve

![image](https://user-images.githubusercontent.com/18244055/231760131-0f74f436-dc36-45e8-9dd3-1d42a7440038.png)

E poi visto che userò la trasformazione CatBoostEncoder
```
classetrasformazionecategorie.CatBoostEncoder(cols=str_cols)
```
I metodi che mi sono copiato sono:
* Ordinal or Label Encoder
* Target Encoder
* M-Estimate encoder
* James -Stein Encoder
* Leove-one-out encoder
* Catbosst encoder
Vediamo cosa fanno dopo
Tuttavia, gli encoder più stabili e precisi sono gli encoder basati su target con doppia convalida: Catboost Encoder, James-Stein Encoder e Target Encoder;
encoder.fit_transform() sull'intero train è una strada verso il nulla: si è scoperto che la convalida singola è un'opzione molto migliore rispetto alla convalida None comunemente usata. Se vuoi ottenere un punteggio elevato stabile, Double Validation è la tua scelta, ma tieni presente che richiede molto più tempo per essere addestrato;
Vediamo il codice che ho usato
La prima cosa che devi vedere se nelle variabili categoriche ci sono null vanno codificate ,le ho codificate come ‘N.A’:
```
dataset_ = dataset.toPandas().fillna('N.A')
```
Se non lo metti non funziona .
Vediamo il codice

```
# from pyspark.sql import functions as F
from transforms.api import transform_df, Input, Output
import pandas as pd
from pyspark.sql.types import StructField, StructType, StringType, ArrayType
from librerie import classetrasformazionecategorie
@transform_df(
    Output("/Users/UR00601/category_encoder/datasets/Trasformazione_categoriche"),
    pool=Input("/uci/Consumer Finance/progetti/models/loans_model/production/compact/versionlastoldmodel/trainingoutput/complete_2019_distinct_df"),
)
def compute(ctx, pool):
    list_drop = ["customer_key", "modello_di_riferimento", "hh_key", "privacy_profilazione"]
    pool = pool.drop(*list_drop)
```
la prima cos ache faccio è portarmi la libreria contenente le classi con la trasformazione delle variabili categoriche:
```
    def categorizzazione(dataset, target):
        schema = StructType([StructField('variabile', StringType()),
                             StructField('name', ArrayType(StringType())),
                             StructField('value', ArrayType(StringType()))]
                             )
```

Come output uscirò con un dataframes con tre colonne :
una contenente il nome della variabile ,la seconda una lista contenente le modalità della variabile e la terza la trasformazione numerica delle modalità delle variabili categoriche. Ecco l’output che avrò:

![image](https://user-images.githubusercontent.com/18244055/231760465-9365ba84-3844-4f56-8958-7d34ab005e1e.png)
 
Il resto del codice:
```
        dt = pd.DataFrame(columns=['variabile', 'name', 'value'])
        str_cols = [f.name for f in dataset.schema.fields if isinstance(f.dataType, StringType)]
        selctcolumn = [x for x in str_cols] + [target]
        dataset = dataset.select(selctcolumn)
        dataset_ = dataset.fillna('N.A').toPandas() # devi trasformare i null
        df_ = dataset_[[x for x in str_cols] + [target]]
        y = df_[target]
        encoder = classetrasformazionecategorie.CatBoostEncoder(cols=str_cols)    \
            .fit(df_, y)\
            .transform(df_).drop(target, axis=1)
        encoder.columns = [f'{x}_num' for x in str_cols]
        for x in str_cols:
            duplicate = dataset_[x].drop_duplicates().to_list()
            valori = encoder[f'{x}_num'].drop_duplicates().to_list()
            dt = dt.append({'variabile': x, 'name': duplicate, 'value': valori}, ignore_index=True)
        return ctx.spark_session.createDataFrame(dt, schema=schema)

    target = 'label'
    ll = categorizzazione(pool, target)
```
come vedi metti I missing a N.A e poi scegli come trasformazione classetrasformazionecategorie.CatBoostEncoder ,puoi scegliere altre trasformazioni presenti nella classe.
Ecco tutto il codice:
```
from transforms.api import transform_df, Input, Output
from pyspark.sql.types import StructField, StructType, StringType, ArrayType
from librerie import classetrasformazionecategorie
@transform_df(
    Output("/Users/UR00601/category_encoder/datasets/Trasformazione_categoriche"),
    pool=Input("/uci/Consumer Finance/progetti/models/loans_model/production/compact/versionlastoldmodel/trainingoutput/complete_2019_distinct_df"),
)
def compute(ctx, pool):
    list_drop = ["customer_key", "modello_di_riferimento", "hh_key", "privacy_profilazione"]
    pool = pool.drop(*list_drop)

    def categorizzazione(dataset, target):
        schema = StructType([StructField('variabile', StringType()),
                             StructField('name', ArrayType(StringType())),
                             StructField('value', ArrayType(StringType()))])

        dt = pd.DataFrame(columns=['variabile', 'name', 'value'])
        str_cols = [f.name for f in dataset.schema.fields if isinstance(f.dataType, StringType)]
        selctcolumn = [x for x in str_cols] + [target]
        dataset = dataset.select(selctcolumn)
        dataset_ = dataset.fillna('N.A').toPandas() # devi trasformare i null
        df_ = dataset_[[x for x in str_cols] + [target]]
        y = df_[target]
        encoder = classetrasformazionecategorie.CatBoostEncoder(cols=str_cols)    \
            .fit(df_, y)\
            .transform(df_).drop(target, axis=1)
        encoder.columns = [f'{x}_num' for x in str_cols]
        for x in str_cols:
            duplicate = dataset_[x].drop_duplicates().to_list()
            valori = encoder[f'{x}_num'].drop_duplicates().to_list()
            dt = dt.append({'variabile': x, 'name': duplicate, 'value': valori}, ignore_index=True)
        return ctx.spark_session.createDataFrame(dt, schema=schema)

    target = 'label'
    ll = categorizzazione(pool, target)

    return ll
```
Ecco l’output:
 
![image](https://user-images.githubusercontent.com/18244055/231760711-ad7dee9a-f415-43dc-ace4-1bf9bf7e37bc.png)

Adesso applico al dataset di training
```
from pyspark.sql import functions as F
from transforms.api import transform_df, Input, Output
from itertools import chain
@transform_df(
    Output("/Users/UR00601/category_encoder/datasets/Application_trasformazione"),
    pool=Input("/uci/Consumer Finance/progetti/models/loans_model/production/compact/versionlastoldmodel/trainingoutput/complete_2019_distinct_df"),
    category=Input("/Users/UR00601/category_encoder/datasets/Trasformazione_categoriche")
)
def compute(pool, category):
    variabili_categoriche = category.select('variabile').rdd.map(lambda row: row[0]).collect()  # noqa

    for x in variabili_categoriche:  # noqa
        lls = category.filter(F.col('variabile') == x)
        categorie = lls.select('name').rdd.map(lambda row: row[0]).collect()[0]  # noqa
        valore = lls.select('value').rdd.map(lambda row: row[0]).collect()[0]  # noqa
        dizionario = dict(zip(categorie, valore))
        mapping_expr = F.create_map([F.lit(x) for x in chain(*dizionario.items())])
        pool = pool.fillna('N.A', subset=x).withColumn(f'{x}_num', mapping_expr.getItem(F.col(x)))

    return pool
```
Questa parte è la parte che rimappa le categorie:
```
dizionario = dict(zip(categorie, valore))
mapping_expr = F.create_map([F.lit(x) for x in chain(*dizionario.items())])
Column<b'map(F, 0.06307650679874731, M, 0.07112014595039305)'>
```
E poi applico creando una nuova colonna:
```
pool = pool.withColumn(f'{x}_num', mapping_expr.getItem(F.col(x)))
```
![image](https://user-images.githubusercontent.com/18244055/231762057-f4aa686e-92ac-49bb-8f29-11e6903d1f95.png)

All’interno del dataset ho anche le vecchie variabili categoriche Eliminale.
Importantissimo:Quando applichi ad un nuovo dataset ricordati che se hai una nuova modalita sull’application set li mette a null. Devi percò ricodificarli a mano mettendo esempio  -999 .basta mettere:
```
return pool.fillna(-999, subset=variabili_categoriche)
```

Nel caso in cui ndl train set non hai missing mentre nel dataset di application li hai avendo messo
```
pool.fillna('N.A', subset=x)
```
lui mette a N:A i missing ma poi non essendo mappata mette i valori missing a null quindi sistemi con 
```
pool.fillna(-999, subset=variabili_categoriche)
```
**Tecniche di codifica categoriale della libreria category encoding**
La regolarizzazione è un must per i codificatori basati su target.
Se stai cercando una migliore comprensione della codifica categoriale, ti consiglio di prendere carta e penna e fare i tuoi calcoli con le formule che ho fornito di seguito. Non ci vorrà molto tempo, ma è davvero utile. Nelle formule utilizzerò i seguenti parametri:
* y e y+ — il numero totale di osservazioni e il numero totale di osservazioni positive (y=1);
* xi, yi — l'i-esimo valore di categoria e obiettivo;
* n e n+ — il numero di osservazioni e il numero di osservazioni positive (y=1) per un dato valore di una colonna categoriale;
* a — un iperparametro di regolarizzazione (selezionato da un utente), prior — un valore medio del target.
* Il set di dati del train di esempio è simile al seguente:
![image](https://user-images.githubusercontent.com/18244055/231762381-6e2a6efc-0cda-41c7-a62f-59ad2e517202.png)
* y=10, y+=5;
* n di ”D”, yi=1 per la nona riga del dataset (l'ultima osservazione);
* Per la categoria B: n=3, n+=1;
* prior = y+/ y= 5/10 = 0,5.
Con questo in mente, partiamo da quelli semplici aumentando gradualmente la complessità dell'encoder.

**Label Encoder (LE) or Ordinal Encoder (OE)**
 
Non considera la variabile target.
Il modo più comune per gestire le categorie è semplicemente mappare ogni categoria con un numero. Applicando tale trasformazione, un modello tratterebbe le categorie come numeri interi ordinati, il che nella maggior parte dei casi è sbagliato. Tale trasformazione non dovrebbe essere utilizzata "così com'è" per diversi tipi di modelli (modelli lineari, KNN, reti neurali, ecc.). Durante l'applicazione dell'aumento del gradiente, può essere utilizzato solo se il tipo di colonna è specificato come "category":
df['category_representation'] = df['category_representation'].astype('category')

Le nuove categorie in Label Encoder vengono sostituite con "-1" o None. Se stai lavorando con dati tabulari e il tuo modello sta aumentando il gradiente (in particolare la libreria LightGBM, attento però perche LightGBM se i valori categoriali sono negativi li tratta come missing), LE è il modo più semplice ed efficiente per lavorare con le categorie in termini di memoria (il tipo di categoria in python consuma molta meno memoria del tipo di oggetto ).
```
encoder = OrdinalEncoder(cols=["category_representation"])
temp = encoder.fit_transform(df_train, df_train["target"])
display(temp)
temp = encoder.transform(df_test)
display(temp)
```
![image](https://user-images.githubusercontent.com/18244055/231762964-c45d626f-6cd3-4a4f-8710-29ea3fea9986.png)

Importante nel train set non avevi la NewCategory ma solo sul test quando applica la OrdinalEncoder al test mette la NewCategory a -1.0.

**One-Hot-Encoder (OHE) (dummy encoding)**
![image](https://user-images.githubusercontent.com/18244055/231763040-6400ebb7-f830-42c9-a642-7d3ef02685c7.png)

One Hot Encoding è un altro modo semplice per lavorare con colonne categoriali. Prende una colonna categoriale che è stata codificata per etichetta e quindi divide la colonna in più colonne. I numeri vengono sostituiti da 1 e 0 a seconda di quale colonna ha quale valore.
OHE espande le dimensioni del tuo set di dati, il che lo rende un codificatore inefficiente in termini di memoria. Esistono diverse strategie per superare il problema della memoria con OHE, una delle quali sta lavorando con una rappresentazione di dati sparse e non dense.
```
encoder = OrdinalEncoder(cols=["category_representation"])
temp = encoder.fit_transform(df_train, df_train["target"])
display(temp)
temp = encoder.transform(df_test)
display(temp)
```
 
![image](https://user-images.githubusercontent.com/18244055/231763157-5957cdc1-3dd6-47f9-95da-7014b2faefc5.png)

Anche in questo caso la NewCategory è presente solo nel test come vedi non crea una nuova colonna per questa categoria.

**Frequency Encoder**
![image](https://user-images.githubusercontent.com/18244055/231763224-825b1bd2-e01f-4ad0-9976-42cfc6595097.png)

La codifica della frequenza conta il numero di occorrenze di una categoria nel set di dati. Nuove categorie nel set di dati di test codificate con "1" o conteggi di categoria in un set di dati di test, il che rende questo codificatore un po' complicato: la codifica per diverse dimensioni del batch di test potrebbe essere diversa. Dovresti pensarci in anticipo e rendere la preelaborazione del treno il più vicino possibile al test.
Per evitare tale problema, potresti anche considerare l'utilizzo di una variazione dell'encoder di frequenza — Rolling Frequency Encoder (RFE). RFE conta il numero di occorrenze di una categoria per gli ultimi dt timestep da una data osservazione (ad esempio, per dt= 24 ore).
Tuttavia, la codifica della frequenza e l'RFE sono particolarmente efficienti quando la colonna della tua categoria ha "code lunghe", ovvero diversi valori frequenti e quelli rimanenti hanno solo pochi esempi nel set di dati. In tal caso, la codifica della frequenza catturerebbe la somiglianza tra colonne rare.
```
class FrequencyEncoder:
    def __init__(self, cols):
        self.cols = cols
        self.counts_dict = None

    def fit(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        counts_dict = {}
        for col in self.cols:
            values, counts = np.unique(X[col], return_counts=True)
            counts_dict[col] = dict(zip(values, counts))
        self.counts_dict = counts_dict

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        counts_dict_test = {}
        res = []
        for col in self.cols:
            values, counts = np.unique(X[col], return_counts=True)
            counts_dict_test[col] = dict(zip(values, counts))

            # if value is in "train" keys - replace "test" counts with "train" counts
            for k in [key for key in counts_dict_test[col].keys() if key in self.counts_dict[col].keys()]:
                counts_dict_test[col][k] = self.counts_dict[col][k]

            res.append(X[col].map(counts_dict_test[col]).values.reshape(-1, 1))
        res = np.hstack(res)

        X[self.cols] = res
        return X

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        self.fit(X, y)
        X = self.transform(X)
        return X
encoder = FrequencyEncoder(cols=["category_representation"])
temp = encoder.fit_transform(df_train, df_train["target"])
display(temp)
temp = encoder.transform(df_test)
display(temp)
```

**Target Encoder (TE)**

 
![image](https://user-images.githubusercontent.com/18244055/231763363-74f4ba99-6d42-4231-8d1e-ff5454a1a78a.png)

Target Encoding è probabilmente diventato il tipo di codifica più popolare a causa delle competizioni di Kaggle. Richiede informazioni sul target per codificare le categorie, il che lo rende estremamente potente. I valori della categoria codificata vengono calcolati secondo le seguenti formule:
 
![image](https://user-images.githubusercontent.com/18244055/231763414-a2f5ecdc-72b9-41a5-8d75-625ccfd5eaca.png)

Qui, mdl — dati min (campioni) in leaf, un — parametro di smoothing, che rappresenta il potere di regolarizzazione. I valori consigliati per mdl e a sono compresi nell'intervallo da 1 a 100. I nuovi valori di categoria e i valori con un'unica apparizione nel set di dati del treno vengono sostituiti con quelli precedenti. Target Encoder è uno strumento potente, ma presenta un enorme svantaggio: la dispersione del target: utilizza le informazioni sul target. A causa della perdita di destinazione, il modello supera i dati di addestramento, il che si traduce in una convalida inaffidabile e punteggi dei test inferiori. Per ridurre l'effetto della perdita di destinazione, possiamo aumentare la regolarizzazione (è difficile mettere a punto quegli iperparametri senza una convalida inaffidabile), aggiungere rumore casuale alla rappresentazione della categoria nel set di dati del treno (una sorta di aumento) o utilizzare la doppia convalida. 
```
encoder = TargetEncoder(cols=["category_representation"])
temp = encoder.fit_transform(df_train, df_train["target"])
display(temp)
temp = encoder.transform(df_test)
display(temp)
```

**M-Estimate Encoder**

 
![image](https://user-images.githubusercontent.com/18244055/231763507-7a6f61f6-f72a-4c54-87a0-d73bb7d5e55a.png)

M-Estimate Encoder è una versione semplificata di Target Encoder. Ha un solo iperparametro — m, che rappresenta il potere di regolarizzazione. Il valore più alto di m si traduce in una contrazione più forte. I valori consigliati per m sono compresi tra 1 e 100.

![image](https://user-images.githubusercontent.com/18244055/231763557-64b0422a-3d2c-489d-ba08-651aade7fa16.png)

In diverse fonti, potresti trovare un'altra formula di M-Estimator. Invece di y+ c'è n al denominatore. Ho scoperto che tale rappresentazione ha punteggi simili.
UPD (17.07.2019): la formula per M-Estimate Encoder nella libreria Categorical Encoder conteneva un bug. Quello di destra dovrebbe avere n al denominatore. Tuttavia, entrambi gli approcci mostrano punteggi abbastanza buoni. Il seguente benchmark viene eseguito tramite la formula "sbagliata".
```
encoder = MEstimateEncoder(cols=["category_representation"])
temp = encoder.fit_transform(df_train, df_train["target"])
display(temp)
temp = encoder.transform(df_test)
display(temp)
```

**Weight Of Evidence Encoder (WOE)**
![image](https://user-images.githubusercontent.com/18244055/231763835-fca1a68c-0d8b-4805-b645-fa96ee63552d.png)

 
Weight Of Evidence è un codificatore basato su target comunemente utilizzato nel punteggio di credito. È una misura della "forza" di un raggruppamento per separare il rischio buono e cattivo (default). Si calcola dall'odds ratio di base:
```
a = Distribution of Good Credit Outcomes
b = Distribution of Bad Credit Outcomes
WoE = ln(a / b)
```
Tuttavia, se utilizziamo le formule così come sono, potrebbe portare a perdite target e overfit. Per evitare ciò, viene indotto il parametro di regolarizzazione a e il WoE viene calcolato nel modo seguente:
![image](https://user-images.githubusercontent.com/18244055/231764070-32b171ee-a1f5-437a-9e03-6b75b7c3779c.png)

```
encoder = WOEEncoder(cols=["category_representation"])
temp = encoder.fit_transform(df_train, df_train["target"])
display(temp)
temp = encoder.transform(df_test)
display(temp)
```

**James-Stein Encoder**
![image](https://user-images.githubusercontent.com/18244055/231764138-31d22ff6-e391-4d37-935e-c782200ad201.png)

James-Stein Encoder è un codificatore basato su target. Questo codificatore è ispirato allo stimatore di James-Stein, la tecnica che prende il nome da Charles Stein e Willard James, che hanno semplificato il metodo di stima della media dei vettori casuali gaussiani originali di Stein del 1956. Stein e James hanno dimostrato che uno stimatore migliore del "perfetto" (cioè medio) esiste uno stimatore, il che sembra essere in qualche modo un paradosso. Tuttavia, lo stimatore di James-Stein supera la media campionaria quando ci sono diverse popolazioni sconosciute, non solo una.
L'idea alla base di James-Stein Encoder è semplice. La stima del target medio per la categoria k può essere calcolata secondo la seguente formula:
 
![image](https://user-images.githubusercontent.com/18244055/231764167-fcf8e2d6-15ab-49d6-b0b0-2704dc44126f.png)

La codifica ha lo scopo di migliorare la stima del target medio della categoria (primo componente dell'importo) restringendolo verso una media più centrale (secondo membro dell'importo). L'unico iperparametro nella formula è B: il potere di contrazione. Potrebbe essere inteso come il potere di regolarizzazione, ovvero i valori maggiori di B risulteranno nel peso maggiore della media globale (underfit), mentre i valori più bassi di B sono, il peso maggiore della media della condizione (overfit).
Un modo per selezionare B è sintonizzarlo come un iperparametro tramite la convalida incrociata, ma Charles Stein ha trovato un'altra soluzione al problema:
 
![image](https://user-images.githubusercontent.com/18244055/231764195-752f932a-e076-4902-b398-e5e42bf534d2.png)

Intuitivamente, la formula può essere vista nel seguente senso: se non potessimo fare affidamento sulla stima della categoria media da raggiungere (ha una varianza elevata), significa che dovremmo assegnare un peso maggiore alla media globale.
Aspetta, ma come potremmo fidarci della stima della varianza se non potessimo fare affidamento sulla stima della media? Bene, possiamo dire che la varianza tra tutte le categorie è la stessa ed è uguale alla varianza globale di y (che potrebbe essere una buona stima, se non abbiamo troppi valori categoriali univoci; è chiamata varianza aggregata o aggregata modello) o sostituire le varianze con errori standard quadrati, che penalizzano piccoli conteggi di osservazione (modello indipendente).
Sembra abbastanza giusto, ma James-Stein Estimator ha un grosso svantaggio: è definito solo per la distribuzione normale (che non è il caso per qualsiasi attività di classificazione). Per evitarlo, possiamo convertire i target binari con un rapporto log-odds come è stato fatto in WoE Encoder (che viene utilizzato per impostazione predefinita perché è semplice) o utilizzare la distribuzione beta.
```
encoder = JamesSteinEncoder(cols=["category_representation"])
temp = encoder.fit_transform(df_train, df_train["target"])
display(temp)
temp = encoder.transform(df_test)
display(temp)
```

**Leave-one-out Encoder (LOO)**
 
![image](https://user-images.githubusercontent.com/18244055/231764368-7c443ebf-b07d-42c6-b65c-cd1a6568b9c0.png)


La codifica leave-one-out (LOO o LOOE) è un altro esempio di codificatori basati su target. Il nome del metodo parla chiaramente da sé: calcoliamo l'obiettivo medio della categoria k per l'osservazione j se l'osservazione j viene rimossa dal set di dati:

![image](https://user-images.githubusercontent.com/18244055/231764413-e9028e53-e27e-415f-ab79-b869da966612.png)

Durante la codifica del set di dati di test, una categoria viene sostituita con l'obiettivo medio della categoria k nel set di dati del train:

![image](https://user-images.githubusercontent.com/18244055/231764461-c4a67596-93c8-4246-99d5-a44e702544ff.png)
 
Uno dei problemi con LOO, proprio come con tutti gli altri codificatori basati su target, è la perdita di target. Ma quando si tratta di LOO, questo problema diventa davvero drammatico, per quanto possiamo classificare perfettamente il set di dati di allenamento effettuando una singola divisione: la soglia ottimale per la categoria k potrebbe essere calcolata con la seguente formula:

![image](https://user-images.githubusercontent.com/18244055/231764498-99dc3de8-2164-4a62-bc46-e4332a14b43c.png)
 
Un altro problema con LOO è uno spostamento tra i valori nel train e i campioni di test. Puoi osservarlo dall'immagine sopra. I valori possibili per la categoria "A" nel campione del train sono 0,67 e 0,33, mentre in quello di prova — 0,5. È il risultato del diverso numero di conteggi nei set di dati del train e del test: per la categoria "A" il denominatore è uguale a n per il test e n-1 per il set di dati del treno. Tale cambiamento può ridurre gradualmente le prestazioni dei modelli ad albero.
```
encoder = LeaveOneOutEncoder(cols=["category_representation"])
temp = encoder.fit_transform(df_train, df_train["target"])
display(temp)
temp = encoder.transform(df_test)
display(temp)
```

**Catboost Encoder**

 
![image](https://user-images.githubusercontent.com/18244055/231764638-91882ac2-5a43-449b-8c8f-c9a4b7a57760.png)

Catboost è un codificatore categoriale basato su target creato di recente. Ha lo scopo di superare i problemi di perdita di destinazione inerenti a LOO. Per fare ciò, gli autori di Catboost hanno introdotto l'idea di "tempo": l'ordine delle osservazioni nel set di dati. Chiaramente, i valori della statistica target per ogni esempio si basano solo sulla cronologia osservata. Per calcolare la statistica per l'osservazione j nel set di dati del train, possiamo usare solo le osservazioni, che sono raccolte prima dell'osservazione j, cioè i≤j:
 
![image](https://user-images.githubusercontent.com/18244055/231764689-c55b58ed-b372-4699-96eb-7e2ce2bc1e11.png)

Per evitare l'overfitting, il processo di codifica del target per il set di dati del train viene ripetuto più volte su versioni mescolate del set di dati e viene calcolata la media dei risultati. I valori codificati dei dati di test vengono calcolati allo stesso modo di LOO Encoder:

![image](https://user-images.githubusercontent.com/18244055/231764748-cb34d3e1-79ed-41fa-a297-99f12734d54f.png)

 
La codifica Catboost è uno dei principali vantaggi di CatBoost, la libreria per l'aumento del gradiente, che ha mostrato risultati all'avanguardia su diversi set di dati tabulari quando è stata presentata da Yandex.

Molti algoritmi di apprendimento automatico richiedono che i dati siano numerici. Quindi, prima di addestrare un modello, dobbiamo convertire i dati categoriali in forma numerica. Sono disponibili vari metodi di codifica categoriale. Catboost è uno di questi. Catboost è un codificatore categoriale basato su target. È un codificatore supervisionato che codifica le colonne categoriali in base al valore target. Supporta obiettivi binomiali e continui.
Target encoding è una tecnica popolare utilizzata per la codifica categoriale. Sostituisce una caratteristica categoriale con il valore medio del Target corrispondente a quella categoria nel set di dati di addestramento combinato con la probabilità dell'obiettivo sull'intero set di dati. Ma questo introduce una perdita di destinazione poiché l'obiettivo viene utilizzato per prevedere l'obiettivo. Tali modelli tendono ad essere sovradimensionati e non si generalizzano bene in circostanze invisibili.
Un codificatore CatBoost è simile alla Target Encoding, ma prevede anche un principio di ordinamento per superare questo problema di dispersione del target. Utilizza il principio simile alla convalida dei dati delle serie temporali. I valori della statistica target si basano sulla cronologia osservata, ovvero la probabilità target per la caratteristica corrente viene calcolata solo dalle righe (osservazioni) precedenti.
Vediamo i parametri che si possono selezionare
* **verbose**: verbosità dell'output, ovvero se stampare o meno l'output di elaborazione sullo schermo. 0 per nessuna stampa, valore positivo per la stampa delle elaborazioni intermedie.
* **cols**: un elenco di features (colonne) da codificare. Per impostazione predefinita, è None a indicare che tutte le colonne con un tipo di dati object devono essere codificate.
* **drop_invariant**: True significa eliminare le colonne con varianza zero (stesso valore per ogni riga). False, per impostazione predefinita.
* **return_df**: True per restituire un dataframe pandas da transform, False restituirà invece un array numpy.True, per impostazione predefinita.
* **handle_missing**: modo di gestire i valori mancanti (non compilati). error genera un valore mancante error, return_nan restituisce NaN e value restituisce la media target. L'impostazione predefinita è il valore.
* handle_unknown: modo di gestire i valori sconosciuti (non definiti). Le opzioni sono le stesse del parametro handle_missing.
* ++sigma**: Viene utilizzato per ridurre l'overfitting. I dati di addestramento vengono aggiunti con il rumore di distribuzione normale, mentre i dati di test non vengono modificati. sigma è la deviazione standard di quella distribuzione normale.
* **a**: Valore float per la levigatura additiva. È necessario per gli scenari in cui attributi o punti dati non erano presenti nel set di dati di addestramento ma potrebbero essere presenti nel set di dati di test. Per impostazione predefinita, è impostato su 1. 

```
encoder = CatBoostEncoder(cols=["category_representation"])
temp = encoder.fit_transform(df_train, df_train["target"])
display(temp)
temp = encoder.transform(df_test)
display(temp)
```


# Missing Numeriche

 L’imputazione dei missing  la posso fare n due modi :
* Imputer di spark
* Creare un dataframes tramite spark contenente per ogni variabile il valore da sostituire per ogni variabile

**Imputer di Pyspark**
La mediana è spesso una scelta migliore della media. La mediana garantisce che metà dei dati sia superiore al valore dato e metà dei dati sia inferiore. La media, al contrario, è vulnerabile agli outlier.Importante se hai una variabile che ha tanti missing va in errore devi eliminare.
```   
def get_imputer(df):
        from pyspark.ml.feature import Imputer
        float_cols = [col for col,col_type in df.dtypes if col_type == 'double']
        imputer = Imputer(inputCols=float_cols, \
            outputCols=float_cols).setStrategy("median")
        out_df = imputer.fit(df).transform(df)
        return out_df 

    df = get_imputer(df) 
```

Inputer lo devo salvare con **foundry_ml** e poi utilizzarlo per applicarlo all’application

**Creare un dataframes tramite spark contenente per ogni variabile il valore da sostituire per ogni variabile**
Sostituisco i missing con la mediana, posso anche prendere la media.Lo faccio per le sole variabili numeriche:
```
def median(unnamed):
    from pyspark.sql.types import StructField, StructType, StringType, ArrayType
    num_cols = [f.name for f in unnamed.schema.fields if not isinstance(f.dataType, StringType)]
    df =  unnamed.select(*num_cols).fillna(0)\
                 .summary().filter("summary = '50%'").toPandas() #mi estrggo la mediana
    df_unpivoted = df.T.reset_index()
    df_unpivoted.columns = ['variabile', 'mediana'] 
    return spark.createDataFrame(df_unpivoted)
```

Devi mettere fillna(0) qyesto perché in questo esempio haivariabili con più del 50% di missing ,qui devi capire cosa fare ,lo fai perché latrimenti ti dirà che per alcune variabili la mediana è uguale a none e il passo dopo ti va in errore nel fillna
mi resituiece il seguente dataframes : 

![image](https://user-images.githubusercontent.com/18244055/231766411-e2e3122d-056b-42f5-b3e4-c4f6ce72f618.png)


Lo applico al dataset 
```
def unnamed_1(unnamed, median):
    import pandas as pd
    median = median.filter(~F.col('variabile').isin(['label','summary']))
    df = median.toPandas()
    dizionario = pd.Series(df['mediana'].values,index=df['variabile']).to_dict()
    print(dizionario)
    return unnamed.fillna(dizionario)
```

Adesso non hai missing


# Feature Selection

* Metodi Basati sui filtri
* Classe con prima selezione delle feature
* Scegliere numero di variabili da lasciare nel modello (Metodo Lorenzo)
* Metodo basato su Pyspark (Lorenzo)
* BorutaShap (questo metodo è importantissimo, è il primo che devi usare)
* Permutation Variable selection
* Shap Feature Selection
    * BORUTA
    * BORUTA SHAP
    * RECURSIVE FEATURE ELIMINATION (RFE)
    * RECURSIVE FEATURE ELIMINATION (RFE) SHAP
    * RECURSIVE FEATURE ADDITION (RFA) 
    * RECURSIVE FEATURE ADDITION (RFA) SHAP
* Cross Validation in Sklearn K-Fold Stratified K-Fold (Stratified K-Fold è ottima per variabili target sbilanciate)
* Diversi metodi messi insieme (Correlazione di Pearson,Chi-squared,Recursive Feature elimination,Lasso,SelectFromModel)
* Tecniche selezione Features(tra cui VIF,P-value questa parte la devi vedere bene)
* Colonne Collineari
* Lasso Regression
* Recursive Feature Elimination
* Mutual Information
* Analisi del componenti principale
* Importanza delle features
* Permutation Importance 
* Variance Inflation Factor (VIF)
* LDA
* Mean Decrease in Impurity
* Drop column importance a.k.a Leave One Co-variate Out (LOOC)

**Metodi Basati sui filtri**
Con questi metodi elimini le prime variabili in modo certo.

**Variabile categoriche**
Per le variabili categoriche si eliminano le variabili che hanno un solo valore
```
# per le categoriche se hanno un valore univoco
colonne_categoriche =  df.select_dtypes([bool, object]).columns
categoriche_costanti = df[colonne_categoriche].nunique()[lambda x : x<2].index.tolist()
print(f'variabili categoriche univoche = {categoriche_costanti}')
```

mi restituisce una lista di eventuali variabili con una sola modalità
Variabile continue
Dai modelli si eliminano le variabili che hanno varianza bassisima.L’ho applico al dataset con i valori missing inputati, prova a farlo anche per un dataset che non ha missing inputati:
```
import numpy as np
from sklearn.feature_selection import VarianceThreshold
#eliminazione variabili con  varianza zero
# si effettua solo sulle variabili numeriche
df = miss_imputation.toPandas()
colonne_numeriche = df.select_dtypes([np.number]).columns
num_const=VarianceThreshold(threshold=0)
num_const.fit(df[colonne_numeriche])
variabili_numeriche_con_zero_variance = list(set(df[colonne_numeriche].columns) - set(colonne_numeriche[num_const.get_support()]))
print(f'variabili con varianza zero = {variabili_numeriche_con_zero_variance}')
```

mi ha restituito una lista contenente un elenco di variabili
```
variabili con varianza zero = ['TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_sum_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_count_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_max_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_90_perc_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_sd_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_median_feature_over_12month']
```

Posso eliminare anche le variabili che hanno un solo valore :
```
#eliminazione di colonne che contengono quasi un solo valore
# sono quelle variabili che hanno un valore pari al 99% del totale

soglia =0.999 # puoi ridurre la soglia
variabili_quasi_costanti=[]
num_row = df.shape[0]
for col in df.columns:
    top_val = (df[col].value_counts()/num_row).sort_values(ascending=False).values[0]
    if top_val >= soglia:
        variabili_quasi_costanti.append(col)
```
mi restituisce una lista
```
variabili costanti = ['TRANSACTIONAL_DATA_ENTRATE_insurance_model_amount_median_feature_over_12month', 'TRANSACTIONAL_DATA_ENTRATE_taxes_model_amount_median_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_legals_model_amount_max_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_legals_model_amount_median_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_legals_model_amount_90_perc_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_max_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_sum_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_sd_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_count_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_median_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_occasional_incomes_model_amount_90_perc_feature_over_12month', 'TRANSACTIONAL_DATA_USCITE_school_and_education_model_amount_max_feature_over_12month']
```
anche queste variabili posso essere eliminate.
Ci potrebbero essere variabili duplicate,contenete le stesse info.
```
# dupicazione di colonne (colonne uguali) questa temo che possa esplodere con dataset molto grandi
#non ho capito se ti restituisce le due  colonne duplicate o le colonne che sono duplicate ad altre verifica
X_train_transposed = df.T
dup_cols=X_train_transposed[X_train_transposed.duplicated()].index.tolist()
print(f'variabili duplicate ={dup_cols}')
    
return spark.createDataFrame(df[dup_cols])
```
ti restituisce un elenco di variabili che hanno gli stessi valori in questo caso eliminane una delle due.
Fai un modello XGBOOST con grafico nel capitolo 11 di intepretation machine learnig with Python e fai anche un grafico con le feture più importanti, inoltre fatti dare output con variabili più importanti da usare nel metodo successivo.

Scegliere numero di variabili da lasciare nel modello (Metodo Lorenzo)
Quello che ha fatto Lorenzo nei prestiti è stato questo:
```
N_BAGS = 100
TARGET_COL = 'label'
```
Con N_BAGS farà 100 modelli e per ogni modello si calcolerà la feature importance .
Le uniche cose che cambia tra un modello è l’atro è la seed
```
'seed': run_ID dove run_id è uguale al numero di N_BAGS ,se N_Bags = 0 vale zero eccetera.
```
Ad ogni run si salva la feature importance per ogni run.

Primo passaggio
```
from transforms.api import transform_df, Input, Output, configure
from myproject.utils.const import DROP_COLS, TARGET_COL, N_BAGS
from pyspark.sql import functions as F
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, precision_score, roc_auc_score, f1_score, recall_score, log_loss

def transform_generator(run_IDS):
    importances = []

    for run_ID in run_IDS:
        @configure(profile=['DRIVER_CORES_MEDIUM', 'DRIVER_MEMORY_LARGE', 'AUTO_BROADCAST_JOIN_DISABLED'])
        @transform_df(
            Output(f'/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/importance_{str(run_ID).zfill(3)}'),
            exploded_run=Input('/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/exploded_run')
        )
        def feature_importance_lgbm(exploded_run, ctx, run_ID=run_ID):
            # for each ID=BAG perform basic lightgbm (32 trees) and return score of importance for each feature
            unique_df = exploded_run.filter(F.col('run_ID') == run_ID).toPandas()  
            numeric_features = [c for c in unique_df.columns if c not in DROP_COLS]
            X = unique_df[numeric_features + [TARGET_COL]].astype(float)
            y = X.pop(TARGET_COL)
            dtrain = lgb.Dataset(data=X, label=y)
            lgb_params = {'objective': 'binary',
                          'max_depth': 3,
                          'colsample_bytree': max(10/len(X.columns), np.sqrt(len(X.columns))/len(X.columns)),
                          'subsample': 0.5,
                          'seed': run_ID,
                          'importance_type': 'gain',
                          'boosting_type': 'gbdt',
                          'eta': 0.1,
                          'nthread': 0}
            LGBM_model = lgb.train(lgb_params, train_set=dtrain, num_boost_round=32)
            df = (
                pd.DataFrame(sorted(zip(LGBM_model.feature_name(), LGBM_model.feature_importance('gain'))), columns=['Feature', 'Gain'])
                .groupby('Feature')['Gain']
                .sum()
                .reset_index()
            )
            df.columns = ['feature', 'importance']
            y_probs = LGBM_model.predict(X, raw_score=False)
            y_pred = [1 if x >= 0.5 else 0 for x in y_probs]
            df = df.append(pd.DataFrame([('logloss', log_loss(y, y_probs)),
                                         ('auc', roc_auc_score(y, y_probs)),
                                         ('precision', precision_score(y, y_pred)),
                                         ('f1', f1_score(y, y_pred)),
                                         ('accuracy', accuracy_score(y, y_pred)),
                                         ('recall', recall_score(y, y_pred))], columns=['feature', 'importance']))
            df['run'] = run_ID
            return ctx.spark_session.createDataFrame(df)
        importances.append(feature_importance_lgbm)
    return importances

TRANSFORMS = transform_generator(list(range(N_BAGS)))
```

Nel run 0 le features con il livello di importanza:

![image](https://user-images.githubusercontent.com/18244055/232011173-1ec4cb99-1af1-444a-aadc-9e7a61a06ce1.png)


Nel run esempio 50 sono

 
![image](https://user-images.githubusercontent.com/18244055/232011198-4f4fd9ff-8288-4bc0-b7c2-951b2c59c8ad.png)


Vengono fatti 100 modelli diversi cambiando la seed.


Adesso tutti e 100 dataset creati nel passo precedente vengono messi insieme e create delle statistiche per ogni variabile
```

from transforms.api import transform_df, Input, Output
from myproject.utils.const import N_BAGS
import pyspark.sql.functions as F
from functools import reduce
from pyspark.sql import DataFrame

importances = {f'importance_{str(run_ID).zfill(3)}': Input(f'/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/importance_{str(run_ID).zfill(3)}') for run_ID in range(N_BAGS)}

@transform_df(
    Output("/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/importances_metrics"),
    **importances
)
def my_compute_function(**importances):
    # collect feature importance from each bag and calculate overall importance statistics, preparing for following quantile ranking
    importance_dfs = [v for k, v in importances.items()]
    importance_df = reduce(DataFrame.unionAll, importance_dfs)

    df = (
        importance_df
        .drop('run_ID')
        .groupBy('feature')
        .agg(
            F.mean(F.col('importance')).alias('mean'),
            F.sum(F.col('importance')).alias('sum'),
            F.expr('percentile_approx(importance, array(0.25, 0.5, 0.75), 1000)').alias('percentiles'),
            F.min(F.col('importance')).alias('min'),
            F.max(F.col('importance')).alias('max')
        )
    )

    return df.select(
        'feature', 'mean', 'sum', 'min', 'max', F.col('percentiles')[0].alias('25perc'),
        F.col('percentiles')[1].alias('50perc'), F.col('percentiles')[2].alias('75perc')
    )

```
 
![image](https://user-images.githubusercontent.com/18244055/232012024-cc0f2a90-71bd-4e6c-abda-9c23c9cd5c16.png)

Hai una serie di statistiche riassuntive di quante volte è importante quella variabile la somma dell’importanza la media ecc.

```
from transforms.api import transform_df, Input, Output
import pandas as pd
import pyspark.sql.functions as F
from myproject.utils.const import N_QUANTILES

@transform_df(
    Output("/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/feature_quantile_ranking"),
    importance_metrics=Input("/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/importances_metrics"),
)
def my_compute_function(importance_metrics, ctx):
    # based on average importance among bags, assign feature to correspondent quantile. Quantile ranking based on average importance of features
    stat_importance = (
        importance_metrics
        .filter(~F.col('feature').isin(['logloss', 'auc', 'precision', 'f1', 'accuracy', 'recall']))
        .select('mean', 'feature')
        .toPandas()
    )
    stat_importance['rank'] = stat_importance['mean'].rank(method='first')

    return ctx.spark_session.createDataFrame(
        pd.DataFrame(pd.qcut(stat_importance['rank'], N_QUANTILES, list(range(N_QUANTILES)))).join(stat_importance['feature'])
    )
```

Adesso in funzione della media viene calcolato il rank dove N_QUANTILES = 100

![image](https://user-images.githubusercontent.com/18244055/232012140-95169ce3-2203-4643-bf54-4a88b9fe81f1.png)


Adesso viene preso un dataset di esempio che è il mio vecchio dataset di training e i run con le metriche delle combinazioni delle variabili

```
from transforms.api import transform_df, Input, Output, configure
import pandas as pd
from myproject.utils.const import TARGET_COL, N_QUANTILES
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, roc_auc_score, f1_score, recall_score, log_loss
import lightgbm as lgb

def transform_generator(quantiles):
    performances = []

    for quantile in quantiles:
        @configure(profile=['DRIVER_CORES_MEDIUM', 'DRIVER_MEMORY_EXTRA_LARGE', 'AUTO_BROADCAST_JOIN_DISABLED'])
        @transform_df(
            Output(f'/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/quantile_{str(quantile).zfill(3)}_performance'),
            sampled_2019_df=Input('/uci/Consumer Finance/progetti/models/loans_model/production/dynamic/versionlastoldmodel/outputTraining/sampling_2019_df'),
            quantile_ranking=Input('/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/feature_quantile_ranking')
        )
        def performance_quantiles(sampled_2019_df, quantile_ranking, ctx, quantile=quantile):
            # evaluate prediction on training set using set of features coming from each quantile of features
            quantile_ranking = quantile_ranking.toPandas()
            features = list(quantile_ranking[quantile_ranking['rank'] >= (99-quantile)].feature)
            train, test = sampled_2019_df.select(*features, TARGET_COL).randomSplit([0.7, 0.3])
            X = train.toPandas().astype(float)
            y = X.pop(TARGET_COL)
            dtrain = lgb.Dataset(data=X, label=y)
            lgb_params = {'objective': 'binary',
                          'max_depth': 3,
                          'boosting_type': 'gbdt',
                          'feature_fraction': np.sqrt(len(X.columns))/len(X.columns),
                          'subsample': 0.5,
                          'seed': quantile,
                          'eta': 0.1,
                          'nthread': -1}
            model = lgb.train(lgb_params, dtrain, 32, verbose_eval=100)
            y_probs_train = model.predict(X, raw_score=False)
            y_pred_train = [1 if x >= 0.5 else 0 for x in y_probs_train]
            df = pd.DataFrame(
                [('logloss', log_loss(y, y_probs_train), 'train', features),
                 ('auc', roc_auc_score(y, y_probs_train), 'train', features),
                 ('precision', precision_score(y, y_pred_train), 'train', features),
                 ('f1', f1_score(y, y_pred_train), 'train', features),
                 ('accuracy', accuracy_score(y, y_pred_train), 'train', features),
                 ('recall', recall_score(y, y_pred_train), 'train', features)], columns=['performance', 'value', 'ts', 'features'])
            X_test = test.toPandas().astype(float)
            y_test = X_test.pop(TARGET_COL)
            y_probs_test = model.predict(X_test, raw_score=False)
            y_pred_test = [1 if x >= 0.5 else 0 for x in y_probs_test]
            df_test = pd.DataFrame([
                ('logloss', log_loss(y_test, y_probs_test), 'test', features),
                ('auc', roc_auc_score(y_test, y_probs_test), 'test', features),
                ('precision', precision_score(y_test, y_pred_test), 'test', features),
                ('f1', f1_score(y_test, y_pred_test), 'test', features),
                ('accuracy', accuracy_score(y_test, y_pred_test), 'test', features),
                ('recall', recall_score(y_test, y_pred_test), 'test', features)], columns=['performance', 'value', 'ts', 'features'])
            df_final = pd.concat([df, df_test])
            df_final['run'] = quantile
            return ctx.spark_session.createDataFrame(df_final)
        performances.append(performance_quantiles)
    return performances

TRANSFORMS = transform_generator(list(range(N_QUANTILES)))
```
E si fanno altri 100 modelli .

Come hai visto ptima ha diviso in 100 quantili le variabili in funzione dell’importanza.

Adesso itera da 0 a 99 prendendo prima tutte le variabili da 0 a 99 ,poi quando è 1 tutte le variabili con rank da 1 a 99 e cosi via:

```
quantile_ranking = quantile_ranking.toPandas()
            features = list(quantile_ranking[quantile_ranking['rank'] >= (99-quantile)].feature)
```
e sic rea 100 modelli e le principali metriche di performance. Si crea 100 dataframes anche in questo caso.

Vediamo il primo modello

![image](https://user-images.githubusercontent.com/18244055/232012340-8c81a8ea-eec9-40be-bfae-6833e2b05215.png)
 

Vengono calcolate diverse metriche sia sul train che sul test

Adesso rimette tutto insieme

```
from transforms.api import transform_df, Input, Output
from functools import reduce
from pyspark.sql import DataFrame
from myproject.utils.const import N_QUANTILES

q_inputs = {f'quantile_{str(quantile).zfill(3)}': Input(f'/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/quantile_{str(quantile).zfill(3)}_performance') for quantile in range(N_QUANTILES)}

@transform_df(
    Output("/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/incremental_metrics"),
    **q_inputs
)
def my_compute_function(**q_inputs):
    # union of all the evaluations
    # the choice of best quantile of features is based on metrics at this contour /uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/Feature Selection | Plot
      
    q_dfs = [v for k, v in q_inputs.items()]

    return reduce(DataFrame.unionAll, q_dfs)
```

![image](https://user-images.githubusercontent.com/18244055/232012520-f6b6d587-ac21-4d9d-bad1-7258acd632b9.png)
 
Puoi vedere  output anche in contur

![image](https://user-images.githubusercontent.com/18244055/232012607-1dfe8b74-afdd-474f-b9ab-a56fe27cbec5.png)
 
La migliore è la logloss
![image](https://user-images.githubusercontent.com/18244055/232012894-1729bd6b-73e4-4b68-acce-f5b4b44728bb.png) 
Il miglio run è il 10 come vedi la log loss ha il valore più piccolo
Per fare il grafico:
![image](https://user-images.githubusercontent.com/18244055/232013056-de02df38-276b-47a3-9611-060f86588d54.png)

 
Nel train finale del modello e nell’application vengono selezionate le variabili del 10 run
```
    feat_df=Input("/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/incremental_metrics"),

    features = feat_df.loc[(feat_df['run'] == 10) & (feat_df['performance'] == 'auc'), 'features'].values.tolist()[0]

    df = (
        ipt
        .dataframe()
        .select(*expr)
        .select(*features, 'dt_riferimento', 'customer_key')
        .repartition(200)
        .withColumn('partition_id', F.spark_partition_id())
        # .filter(F.col('rid_fl') == 0)
    )

```

**Metodo basato su Pyspark (Lorenzo)**
Questo metodo non è stato utilizzato l’algoritmo GTB di Spark ,segue il processo visto prima
```
N_BAGS = 100
TARGET_COL = 'label'
```
Con N_BAGS farà 100 modelli e per ogni modello si calcolerà la feature importance .
Le uniche cose che cambia tra un modello è l’atro è la seed
'seed': run_ID dove run_id è uguale al numero di N_BAGS ,se N_Bags = 0 vale zero eccetera.

Ad ogni run si salva la feature importance per ogni run.

Primo passaggio
```
from transforms.api import transform_df, Input, Output, configure
from myproject.utils.const import DROP_COLS, N_BAGS, TARGET_COL
import pandas as pd
import pyspark.sql.functions as F
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.feature import VectorAssembler

# ATTEMPT BEFORE HIGH PROFILES

def transform_generator(run_IDS):
    importances = []

    for run_ID in run_IDS:
        @configure(profile=['DRIVER_CORES_MEDIUM', 'DRIVER_MEMORY_MEDIUM', 'EXECUTOR_CORES_SMALL', 'EXECUTOR_MEMORY_MEDIUM', 'AUTO_BROADCAST_JOIN_DISABLED'])
        @transform_df(
            Output(f'/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/GBT/importance_{str(run_ID).zfill(3)}'),
            bagging_df=Input('/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/exploded_run')
        )
        def compute_importance(bagging_df, ctx, run_id=run_ID):
            df = bagging_df.filter(F.col('run_ID') == run_ID)
            numeric_features = [c for c in df.columns if c not in DROP_COLS]

            assembler = VectorAssembler(
                inputCols=numeric_features,
                handleInvalid='keep',
                outputCol='features'
            )

            gbt = GBTClassifier(
                labelCol=TARGET_COL,
                featuresCol="features",
                maxIter=32,
                maxDepth=3,
                impurity='variance',
                featureSubsetStrategy='sqrt'
            )
            # fillna
            df = df.fillna(-9999)

            train_df = assembler.transform(df)

            model = gbt.fit(train_df)
            importance_df = (
                pd.DataFrame(
                    {'feature': numeric_features, 'importance': model.featureImportances.toArray(), 'run_ID': run_id}
                )
            )
            df = ctx.spark_session.createDataFrame(importance_df)
            return df

        importances.append(compute_importance)

     return importances
```

Nel run 0 le features con il livello di importanza:
 
![image](https://user-images.githubusercontent.com/18244055/232017358-5ddb70bb-d8eb-4c09-b637-ed46b5802423.png)

Prendiamo il run 20
 
![image](https://user-images.githubusercontent.com/18244055/232017324-3d0d0169-55fa-43ee-9fad-f9498114b11d.png)

Vengono fatti 100 modelli diversi cambiando la seed.


Adesso tutti e 100 dataset creati nel passo precedente vengono messi insieme e create delle statistiche per ogni variabile
```
from transforms.api import transform_df, Input, Output
from myproject.utils.const import N_BAGS
import pyspark.sql.functions as F
from functools import reduce
from pyspark.sql import DataFrame

importances = {f'importance_{str(run_ID).zfill(3)}': Input(f'/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/importance_{str(run_ID).zfill(3)}') for run_ID in range(N_BAGS)}

@transform_df(
    Output("/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/importances_metrics"),
    **importances
)
def my_compute_function(**importances):
    # collect feature importance from each bag and calculate overall importance statistics, preparing for following quantile ranking
    importance_dfs = [v for k, v in importances.items()]
    importance_df = reduce(DataFrame.unionAll, importance_dfs)

    df = (
        importance_df
        .drop('run_ID')
        .groupBy('feature')
        .agg(
            F.mean(F.col('importance')).alias('mean'),
            F.sum(F.col('importance')).alias('sum'),
            F.expr('percentile_approx(importance, array(0.25, 0.5, 0.75), 1000)').alias('percentiles'),
            F.min(F.col('importance')).alias('min'),
            F.max(F.col('importance')).alias('max')
        )
    )

    return df.select(
        'feature', 'mean', 'sum', 'min', 'max', F.col('percentiles')[0].alias('25perc'),
        F.col('percentiles')[1].alias('50perc'), F.col('percentiles')[2].alias('75perc')
    )

```
 
![image](https://user-images.githubusercontent.com/18244055/232017475-dce0e30b-4a7e-47f4-8c38-00b4ebc0a238.png)


Hai una serie di statistiche riassuntive di quante volte è importante quella variabile la somma dell’importanza la media ecc.

```
from transforms.api import transform_df, Input, Output
import pandas as pd
import pyspark.sql.functions as F
from myproject.utils.const import N_QUANTILES

@transform_df(
    Output("/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/feature_quantile_ranking"),
    importance_metrics=Input("/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/importances_metrics"),
)
def my_compute_function(importance_metrics, ctx):
    # based on average importance among bags, assign feature to correspondent quantile. Quantile ranking based on average importance of features
    stat_importance = (
        importance_metrics
        .filter(~F.col('feature').isin(['logloss', 'auc', 'precision', 'f1', 'accuracy', 'recall']))
        .select('mean', 'feature')
        .toPandas()
    )
    stat_importance['rank'] = stat_importance['mean'].rank(method='first')

    return ctx.spark_session.createDataFrame(
        pd.DataFrame(pd.qcut(stat_importance['rank'], N_QUANTILES, list(range(N_QUANTILES)))).join(stat_importance['feature'])
    )
```

Adesso in funzione della media viene calcolato il rank dove N_QUANTILES = 100

 
![image](https://user-images.githubusercontent.com/18244055/232017535-0944a1f4-6897-489a-9380-e743bc7725c0.png)


Adesso viene preso un dataset di esempio che è il mio vecchio dataset di training e i run con le metriche delle combinazioni delle variabili

```
from transforms.api import transform_df, Input, Output, configure
from myproject.utils.const import TARGET_COL, N_QUANTILES
from pyspark.sql.types import FloatType
import pyspark.sql.functions as F
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.mllib.evaluation import MulticlassMetrics

#ATTEMPT BEFORE HIGH PROFILES

def transform_generator(quantiles):
    importances = []

    for quantile in quantiles:
        @configure(profile=['DRIVER_MEMORY_MEDIUM', 'EXECUTOR_MEMORY_MEDIUM'])
        @transform_df(
            Output(f'/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/GBT/quantile_{str(quantile).zfill(3)}_performance'),
            sampled_2019_df=Input('/uci/Consumer Finance/progetti/models/loans_model/production/dynamic/versionlastoldmodel/outputTraining/sampling_2019_df'),
            quantile_ranking=Input('/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/GBT/feature_quantile_ranking')
        )
        def compute_importance(sampled_2019_df, quantile_ranking, ctx, quantile=quantile):

            df = sampled_2019_df
            train_df, test_df = df.randomSplit([0.7, 0.3], seed=quantile)

            quantile_ranking = quantile_ranking.toPandas()

            features = quantile_ranking[(quantile_ranking['rank'] >= (99-quantile)) & (quantile_ranking['feature'] != 'label')].feature.values.tolist()
            model, p_train = performance_train(
                        train_df, features,
                        target_col=TARGET_COL,
                        n_trees=32,
                        max_depth=3,
                        nrows=0.5)
            p_tot = p_train.append(performance_test(test_df, model, features))
            p_tot['run'] = quantile
            return ctx.spark_session.createDataFrame(p_tot)

        def performance_test(test, model, features, target_col=TARGET_COL):
            import pandas as pd
            from pyspark.ml.feature import VectorAssembler

            assembler = VectorAssembler(
                inputCols=features,
                handleInvalid='keep',
                outputCol='features'
            )

            lastelement = F.udf(lambda v: float(v[1]), FloatType())
            X = assembler.transform(test)

            # Create both evaluators
            evaluator = BinaryClassificationEvaluator(labelCol=target_col, rawPredictionCol="rawPrediction", metricName='areaUnderROC')

            # Make predicitons
            predictionAndTarget = model.transform(X).select(target_col, "prediction", 'probability', 'rawPrediction')
            rdd_predictionAndTarget = predictionAndTarget.select('prediction', F.col(target_col).cast('double')).rdd
            # Get metric
            auc = evaluator.evaluate(predictionAndTarget)
            metrics = MulticlassMetrics(rdd_predictionAndTarget)
            precision = metrics.precision(1)
            recall = metrics.recall(1)
            predictionAndTarget = (
                predictionAndTarget
               .withColumn('logloss', -F.col(target_col) * F.log(lastelement('probability')) - (1 - F.col(target_col)) * F.log(1 -lastelement('probability')))
            )
            logloss = predictionAndTarget.agg(F.mean('logloss').alias('ll')).collect()[0]['ll']

            df = pd.DataFrame([
                ('logloss', logloss, 'test', features),
                ('auc', auc, 'test', features),
                ('precision', precision, 'test', features),
                ('recall', recall, 'test', features),
                ],
                columns=['performance', 'value', 'ts', 'features'])
            return df

        def performance_train(
            train, features, target_col=TARGET_COL,
            max_depth=3, n_trees=32,
            nrows=0.5
        ):
            import pandas as pd
            from pyspark.ml.feature import VectorAssembler
            lastelement = F.udf(lambda v: float(v[1]), FloatType())
            assembler = VectorAssembler(
                inputCols=features,
                handleInvalid='keep',
                outputCol='features'
            )

            X = assembler.transform(train)

            model = GBTClassifier(
                labelCol="label",
                featuresCol="features",
                maxIter=n_trees,
                maxDepth=3,
                impurity='variance',
                subsamplingRate=nrows,
                featureSubsetStrategy='sqrt'
            ).fit(X)

            # Create both evaluators
            evaluator = BinaryClassificationEvaluator(labelCol=target_col, rawPredictionCol="rawPrediction", metricName='areaUnderROC')

            # Make predicitons
            predictionAndTarget = model.transform(X).select(target_col, "prediction", 'probability', 'rawPrediction')
            rdd_predictionAndTarget = predictionAndTarget.select('prediction', F.col(target_col).cast('double')).rdd
            # Get metrics
            auc = evaluator.evaluate(predictionAndTarget)
            metrics = MulticlassMetrics(rdd_predictionAndTarget)
            precision = metrics.precision(1)
            recall = metrics.recall(1)

            predictionAndTarget = (
                predictionAndTarget
                .withColumn('logloss', -F.col(target_col) * F.log(lastelement('probability')) - (1 - F.col(target_col)) * F.log(1 -lastelement('probability')))
            )
            logloss = predictionAndTarget.agg(F.mean('logloss').alias('ll')).collect()[0]['ll']

            df = pd.DataFrame([
                ('logloss', logloss, 'train', features),
                ('auc', auc, 'train', features),
                ('precision', precision, 'train', features),
                ('recall', recall, 'train', features),
                ],
                columns=['performance', 'value', 'ts', 'features'])

            return model, df

        importances.append(compute_importance)

    return importances

TRANSFORMS = transform_generator(list(range(N_QUANTILES)))
```

E si fanno altri 100 modelli .

Come hai visto ptima ha diviso in 100 quantili le variabili in funzione dell’importanza.

Adesso itera da 0 a 99 prendendo prima tutte le variabili da 0 a 99 ,poi quando è 1 tutte le variabili con rank da 1 a 99 e cosi via:

```
quantile_ranking = quantile_ranking.toPandas()
            features = list(quantile_ranking[quantile_ranking['rank'] >= (99-quantile)].feature)
```

e sic rea 100 modelli e le principali metriche di performance. Si crea 100 dataframes anche in questo caso.

Vediamo il primo modello
![image](https://user-images.githubusercontent.com/18244055/232017668-969335f3-8e67-4e50-9350-ea9b6bcad01a.png)

 

Vengono calcolate diverse metriche sia sul train che sul test

Adesso rimette tutto insieme

```
from transforms.api import transform_df, Input, Output
from functools import reduce
from pyspark.sql import DataFrame
from myproject.utils.const import N_QUANTILES

q_inputs = {f'quantile_{str(quantile).zfill(3)}': Input(f'/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/quantile_{str(quantile).zfill(3)}_performance') for quantile in range(N_QUANTILES)}

@transform_df(
    Output("/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/incremental_metrics"),
    **q_inputs
)
def my_compute_function(**q_inputs):
    # union of all the evaluations
    # the choice of best quantile of features is based on metrics at this contour /uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/Feature Selection | Plot
      
    q_dfs = [v for k, v in q_inputs.items()]

    return reduce(DataFrame.unionAll, q_dfs)
```
![image](https://user-images.githubusercontent.com/18244055/232017767-333c2bdf-aac7-4265-af32-2839edd847e6.png)

Puoi vedere  output anche in contur

![image](https://user-images.githubusercontent.com/18244055/232017821-b07a36bb-eddc-4e76-8095-33687204efa8.png)
 
La migliore è la logloss

![image](https://user-images.githubusercontent.com/18244055/232017881-bd6b1543-433a-47a7-afbf-45b7d8a28c23.png)
 
Il miglio run è il 10 come vedi la log loss ha il valore più piccolo
Per fare il grafico:
 
![image](https://user-images.githubusercontent.com/18244055/232017959-2eb1c3e0-9cf1-4dc9-a33c-d7281c229187.png)

Nel train finale del modello e nell’application vengono selezionate le variabili del 10 run
```   
 feat_df=Input("/uci/Consumer Finance/progetti/Smile/Propensity Models/Dynamic/Feature Selection/lightgbm/incremental_metrics"),

    features = feat_df.loc[(feat_df['run'] == 10) & (feat_df['performance'] == 'auc'), 'features'].values.tolist()[0]

    df = (
        ipt
        .dataframe()
        .select(*expr)
        .select(*features, 'dt_riferimento', 'customer_key')
        .repartition(200)
        .withColumn('partition_id', F.spark_partition_id())
        # .filter(F.col('rid_fl') == 0)
    )

```


**BorutaShap**

Vedremo :
* Parte terorica Boruta Shap
* BorutaShap prima applicazione
* BorutaShap cross-validation(il metodo migliore di tutti)
* Selezione Migliori variabili post BorutaShap non correlate

Parte terorica Boruta Shap

![image](https://user-images.githubusercontent.com/18244055/232019230-4c25c19a-f51e-429c-944a-23b2e6ff7ec4.png)

Non è presente in Foundry mi sono scaricato la classe è salvata nel file:

![image](https://user-images.githubusercontent.com/18244055/232019255-d23c2988-e339-420b-943b-b376a18bb9fd.png)

La selezione delle features  è una delle fasi più critiche di una pipeline di machine learning. Potremmo dover lottare con molte features o features inutili, quindi dobbiamo eliminare alcune features. Allora perché la selezione delle features è importante? Poiché possiamo aumentare le prestazioni e la qualità del nostro modello, possiamo ridurre i tempi di allenamento. Non vogliamo addestrare il nostro modello su features non necessarie, eliminiamo le features rumorose (non informative) che non contribuiscono al nostro modello o causano overfitting. La selezione delle features può essere la chiave per un processo di apprendimento automatico di successo.
La selezione delle features è una tecnica in cui scegliamo dai nostri dati le features che contribuiscono maggiormente alla variabile target. In altre parole, scegliamo i migliori predittori per la variabile target in modo da poter prevedere il target con una maggiore precisione e con una varianza inferiore, preferibilmente.
Il primo passo dell'algoritmo Boruta è valutare l'importanza delle features. Questo di solito viene fatto in algoritmi basati su alberi, ma su Boruta le features non competono tra loro, competono con le loro versioni randomizzate chiamate "shadow features".
Supponiamo di avere un set di dati con 3 funzioni e 100 osservazioni. In questo caso facciamo una copia del set di dati e mescoliamo ogni colonna di features. Le features permutate vengono quindi chiamate "shadow features" (nome interessante, tra l'altro) e creano un nuovo set di dati, il set di dati Boruta, unendo tutte e 3 le funzionalità originali e le 3 nuove ombra.
 
![image](https://user-images.githubusercontent.com/18244055/232019512-7888c25b-d0f6-4799-af90-7be0d4a75264.png)

Ora valutiamo l'importanza delle features di tutte e 6 le features utilizzando qualsiasi metodo di preferenza, come RandomForest o qualsiasi altro. L'idea dell'algoritmo Boruta è di selezionare le features che funzionano meglio della pura casualità, rappresentata qui dalle shadow features, quindi confrontiamo l'importanza delle features originali con l'importanza della features shadow. Ogni volta che una caratteristica ha un'importanza superiore a questa soglia, la chiamiamo "hit".
Ora possiamo tenere solo i colpi e scartare gli altri, giusto? Ma cosa accadrebbe se alcuni di loro venissero scartati per fortuna? La risposta è sulle iterazioni e questo è il passaggio successivo.
Tutte le features avranno solo due risultati: "hit" o "not hit", quindi possiamo eseguire il passaggio precedente più volte e costruire una distribuzione binomiale delle features.
Considera un set di dati di film con tre caratteristiche: "genre", "audience_score" e “critic_score". Su 20 iterazioni potremmo ottenere i seguenti risultati:

![image](https://user-images.githubusercontent.com/18244055/232019549-bf1c8cb7-45e7-4677-b194-fad6afcb472f.png)

Possiamo posizionare questi risultati su un diagramma di distribuzione binomiale:

![image](https://user-images.githubusercontent.com/18244055/232019567-3c519b07-0d4e-4e59-9a1e-0956a6ee2363.png)

Le code della distribuzione sono la parte più importante. Nell'esempio, ciascuno rappresenta lo 0,5% della probabilità.La variabile genre è caduta sull'area rossa, che è l'area di "rifiuto". Qui siamo sicuri che le features non avranno alcun effetto sulla variabile target.L'area verde è l'area di “accettazione”. Siamo anche sicuri che queste caratteristiche siano predittive e destinate a essere mantenute nel modello. In questo esempio, critical_score è una buona caratteristica che dovrebbe essere mantenuta.
Sulla zona azzurra Boruta è indeciso se la caratteristica sia predittiva o meno. In questo caso possiamo mantenere le caratteristiche e magari anche usare altri metodi per vedere se avrebbero qualche influenza sulla previsione del modello. Nell'esempio, audience__score si trova in quest'area, anche se è vicino alla coda verde.
Manteniamo le features che sono state classificate nelle aree verde e blu e scartiamo quelle nell'area rossa.
Vediamo in python esempio di quello che abbiamo fatto:

```
import pandas as pd
X = pd.DataFrame({'age': [25, 32, 47, 51, 62],
                  'height': [182, 176, 174, 168, 181],
                  'weight': [75, 71, 78, 72, 86]})
y = pd.Series([20, 32, 45, 55, 61], name = 'income') 
```
![image](https://user-images.githubusercontent.com/18244055/232019729-db19e77a-072e-4aa1-a393-37dc19ccd68c.png)

Adesso ci creiamo le variabili shadow:
```
import numpy as np
### make X_shadow by randomly permuting each column of X
np.random.seed(42)
X_shadow = X.apply(np.random.permutation)
X_shadow.columns = ['shadow_' + feat for feat in X.columns]
### make X_boruta by appending X_shadow to X
X_boruta = pd.concat([X, X_shadow], axis = 1)
```
![image](https://user-images.githubusercontent.com/18244055/232040193-fbbd4b59-966d-4353-811b-83bc2ef2e50f.png)

```
### initialize hits counter
hits = np.zeros((len(X.columns)))
### repeat 20 times
for iter_ in range(20):
   np.random.seed(iter_)
   X_shadow = X.apply(np.random.permutation)
   X_boruta = pd.concat([X, X_shadow], axis = 1)
   forest = RandomForestRegressor(max_depth = 5, random_state = 42)
   forest.fit(X_boruta, y)
   ### store feature importance
   feat_imp_X = forest.feature_importances_[:len(X.columns)]
   feat_imp_shadow = forest.feature_importances_[len(X.columns):]
   ### compute hits for this trial and add to counter
   hits += (feat_imp_X > feat_imp_shadow.max())
```
![image](https://user-images.githubusercontent.com/18244055/232040298-2fd8110a-37d5-4e2c-89d3-f535abded1a5.png)


```
import scipy as sp
trials = 20
pmf = [sp.stats.binom.pmf(x, trials, .5) for x in range(trials + 1)]
```
![image](https://user-images.githubusercontent.com/18244055/232040333-47fd2392-4f8c-4745-b804-858d3dd88565.png)

**BorutaShap prima applicazione**
Come modello in Borutashap puoi usare qualsiasi modello ad albero nell’esempio che adesso vediamo l’ho applicato al dataset del modello dei prestiti ed usato come modello CatBoost.
* Primo passaggio. Mi sono copiato la classe BorutaShap

Ecco un pezzo di codice
```
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.datasets import load_breast_cancer, load_boston
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from scipy.sparse import issparse
from scipy.stats import binom_test, ks_2samp
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import random
import pandas as pd
import numpy as np
from numpy.random import choice
import seaborn as sns
import shap
import os
import re
import warnings
warnings.filterwarnings("ignore")

class BorutaShap:
    """
    BorutaShap is a wrapper feature selection method built on the foundations of both the SHAP and Boruta algorithms.
```

* Secondo passaggio.Mi sono importato le librerie e poi ho dovuto campionare con tutto il dataset esplodeva ,ho preso tutti gli 1 e 300000 invece 0.Se non funziona ancora riduci ulteriormente
* Inoltre le variabili categoriche sono da escludere non funzionano con BorutaShap

```
import pandas as pd
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier
import numpy as np
import traitlets
import IPython
import ipywidgets
import catboost as cb
import plotly

var_esclud = ['customer_key','modello_di_riferimento','dt_riferimento','privacy_profilazione','hh_key','train']
catColumns = [nome for nome, tipo in trian_test.dtypes if tipo =='string']
df_one = trian_test.filter(F.col('label') == 1)
df_two = trian_test.filter(F.col('label') == 0).limit(300000)  
var_esclud =  var_esclud +  catColumns
df_ = df_one.unionByName(df_two).drop(*var_esclud)
```

Funziona anche con i valori missing nelle variabili
* Terzo passaggio.Divido la variabile target dal resto delle feature

```
y = df_['label']
df = df_.drop('label',axis=1)
```

* Quarto passaggio .Definisco algoritmo che userò che è catboost ,posso usare qulsiasi altro algoritmo ad albero

```
params = {'loss_function':'Logloss', # objective function
        'eval_metric':'AUC', # metric
        'verbose': 200, 
        'one_hot_max_size':100
        }
model = CatBoostClassifier(**params)
```

Come vedi non ho usato particolari parametri ,qui devi usare un modello più semplice possibile.
* Quinto passagio definiamo Boruta

```
Feature_Selector = BorutaShap(model = model,importance_measure='shap', classification=True)
Feature_Selector.fit(X=df, y=y, n_trials=50, random_state=0)
```

Essendo un problema di classificazione si mette classification=True altrimenti se è un problema di Regressione classification=False
n_trials=50 questo parametro è il più importante, deve essere alto se metti esempio 10 potrebbero uscirti tutte le variabili non importanti,quindi meglio mettere un numero alto ,naturalemnte più è altro più tempo ci vuole.
importance_measure: può essere valorizzata con  shap, gain or permutation.In questo caso ho usato shap.
Output di Boruta
```
# Returns a subset of the original data with the selected features
subset_con_le_Varibili_Selezionate = Feature_Selector.Subset()
print(subset_con_le_Varibili_Selezionate )
```

Mi restituisce le variabili selezionate
```
# Display features to be removed
features_to_remove = Feature_Selector.features_to_remove
```

Mi restituisce le variabili non selezionate

```
Feature_Selector.plot(which_features='all')
```

Mi restituisce il plot di tutte le variabili posso mettere invece di 'all' , 'selected' mi restitusce il plot delle variabili selezionate
![image](https://user-images.githubusercontent.com/18244055/232041123-0256c652-dae5-40cd-86f3-689464831acb.png)
 

Mi posso far restituire un dataframes pandas che contiene i dati con le sole variabili selezionate

```
# Return a subset of the original data with the selected features
X = Feature_Selector.Subset()
X['label'] = y
```

Infine mi faccio restituire il data Frames con tutte le statische delle variabili
```
ll = Feature_Selector.results_stats()
print(ll)
ss = [x.replace(" ", "_") for x in ll.columns]
ll.columns = ss
return spark.createDataFrame(ll)
```
![image](https://user-images.githubusercontent.com/18244055/232041222-6c607237-b0b8-4267-a11a-edf565932d4b.png)

 
 
Ho variabili acceptate e Tentative ma anche Rejected.Se vedi le feature sono ordinate per importanza .Tu considera Median_Imp
Adesso devo tra quelle Accepted e Tentative scegliere le più importanti non correlate seguendo ordine di importanza.Questa parte la vedi alla fine .

**BorutaShap cross-validation(il metodo migliore di tutti)**
Questa parte richiede molto tempo di elaborazione ma è la migliore ,usa la cross-validation.
 
![image](https://user-images.githubusercontent.com/18244055/232041458-0e8d6658-e9a5-49b8-a9d6-c3550639bccd.png)

```
import pandas as pd
from catboost import CatBoostClassifier
import numpy as np
import traitlets
import IPython
import ipywidgets
import catboost as cb
import plotly
from sklearn.model_selection import KFold
var_esclud = ['customer_key','modello_di_riferimento','dt_riferimento','privacy_profilazione','hh_key','train']
catColumns = [nome for nome, tipo in trian_test.dtypes if tipo =='string']
df_one = trian_test.filter(F.col('label') == 1)
df_two = trian_test.filter(F.col('label') == 0).limit(200000)  
var_esclud =  var_esclud +  catColumns
df_ = df_one.unionByName(df_two).drop(*var_esclud)

X_train = df_.filter(F.col('train') ==1).toPandas()
y_train = X_train.pop('label')
X_test = df_.filter(F.col('train') ==0).toPandas()
y_test = X_test.pop('label')
```

la prima cosa che faccio escludo le variabili categoriche e purtroppo visto che altrimenti va in outofMemory, ho ridotto gli zeri a soli 200.000 righe mentre gli 1 li prendo tutti.Mi creo un pandas dataframes vuoto in cui dopo salverò l’output dell’importanza delle singole fold date da borutaShap:

```
feaute_importance = pd.DataFrame(columns=['fold','Features','Mean_Imp','Median_Imp','Min_Imp','Max_Imp','Standard_Deviation_Imp','Decision'])
```

Adesso creo il cross -validation:

```
folds = 5
kf = KFold(n_splits=folds,shuffle=True, random_state=0)
selected_columns = list()

for k, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train)):
    
    print(f"FOLD {k+1}/{folds}")
    
    params = {'loss_function':'Logloss', # objective function
            'eval_metric':'AUC', # metric
            'verbose': 200,
            'one_hot_max_size':100
            }
    model = CatBoostClassifier(**params)
    
    Feature_Selector = BorutaShap(model=model, importance_measure='shap', classification=True)

    Feature_Selector.fit(X=X_train.iloc[train_idx, :], y=y_train.iloc[train_idx], 
                        n_trials=50, random_state=0)

    ll = Feature_Selector.results_stats()
    ss = [x.replace(" ", "_") for x in ll.columns]
    ll.columns = ss
    ll['fold'] = k + 1
    feaute_importance = pd.concat([feaute_importance, ll])
```

Salvo i risultati della feature selector di shap di ogni singola fold in feaute_importance ed in fine me lo faccio restituire come SparkDataframes.
```
return spark.createDataFrame(feaute_importance)
```
Ad ogni fold vengono scelte delle variabili,la maggior parte sono uguali tra le varie fold.
 
![image](https://user-images.githubusercontent.com/18244055/232041633-e391e72e-8fda-4c49-9444-8b94d26f7336.png)

Ecco  l’output finale:

![image](https://user-images.githubusercontent.com/18244055/232041664-77e4c1f3-cf0a-4263-b6d7-6f1d857fb87c.png)
 
Hai ogni singola variabile ripetuta 5 volte quante sono le fold:

![image](https://user-images.githubusercontent.com/18244055/232041698-8adf7eb5-f6ea-4ee8-9283-1ed8dc2f294d.png)


Come vei n_pp è stata accettata in tutte e 5 le folds
Adesso devo far in modo di avere una riga per ogni features
```
def unnamed_2(Boruta_shap_kfold):
    import numpy as np
    df = Boruta_shap_kfold.groupby('Features').pivot('Decision').agg(F.mean('Median_Imp').alias('mean'),F.count("*").alias('n'))\
                          .withColumn('Decision',F.expr("case when Accepted_n >= 1 then  'Accepted'\
                                                               when Tentative_n >= 1 then  'Tentative'\
                                                               else 'Rejected' end"))\
                          .withColumn('Mean_Imp',F.expr("case when Accepted_n >= 1 then  Accepted_mean\
                                                               when Tentative_n >= 1 then  Tentative_mean\
                                                               else Rejected_mean end"))
    return df.selectExpr('Features','Decision as Decision_k_fold','Mean_Imp as Mean_Imp_k_fold')
```

Se almeno una volta una variabile è stata seelzionata come accepted la prendo come accepted se una volta come tentative la prendo come tentative altrimenti rejected
 
![image](https://user-images.githubusercontent.com/18244055/232041784-2cd5355d-2573-4c09-9e32-166874e9c2c1.png)

Adesso metto a confronto i due metodi quello con un solo modello e quello con k-fold.In piu mi sono protato il valore medi della mediana delle varie fold.
Ho fatto due grafici questo è il migliore con utilizzo di seaborn
```
def pp(unnamed_2, Boruta_shap):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import gridspec
    df_Boruta = Boruta_shap.selectExpr('Features','Decision','Median_Imp as Mean_Imp')
    ll = unnamed_2.join(df_Boruta ,on='Features').fillna(0).toPandas()
    import seaborn as sns
    sns.set_theme(style="whitegrid")
    fig = plt.figure(figsize=(30,10))
    ax1 = plt.subplot2grid((4, 5), (0, 0), rowspan=4,colspan=3) # (3,3) 3 righe e 3  colonne
    ax0 = plt.subplot2grid((4, 5), (0, 3), rowspan=1,colspan=2)
    plt.legend(loc='upper right', title='Team') 
    new_style = {'grid': False}
    plt.rc('axes', **new_style)
    g = sns.scatterplot(
        data=ll,
        x="Mean_Imp", y="Mean_Imp_k_fold",
        hue='Decision_k_fold',
        ax = ax1
    )

    for line in range(0,ll.shape[0]):
        g.text(ll.Mean_Imp[line], ll.Mean_Imp_k_fold[line], 
        ll.index[line], horizontalalignment='left',  #ll.Features
        size='small', color='black', weight='ultralight')
    
    ll['index'] = ll.index
    ll['Features_index'] = ll['index'].apply(str) + '-'  + ll['Features']
    ll['x'] = ll['Decision_k_fold'].apply(lambda x: 3 if x =='Accepted' else 2 if x =='Tentative' else 0)
    ll['y'] = ll['Decision_k_fold'].apply(lambda x: 3 if x =='Accepted' else 2 if x =='Tentative' else 0)
    s = sns.scatterplot(
        data=ll,
        x="x", y="y",
        size='Features_index',
        ax = ax0 )
    h, l = ax0.get_legend_handles_labels()
    ax0.clear()
    ax0.legend(h, l, loc='upper right',fontsize=6,ncol=5)
    ax0.axis('off')
    plt.tight_layout()
    plt.show()
```
Questo il grafico

![image](https://user-images.githubusercontent.com/18244055/232041841-87b69a5b-552e-4485-8e06-baad9fed0c58.png)

A destra hai la combinazione tra i due 
 
![image](https://user-images.githubusercontent.com/18244055/232041888-da9c78af-372e-4fdb-91e0-f2b746b1d75c.png)

Queste blu sono le variabili che sono state scelte come variabili Accepted dal kfold .le variabili che si trovano sulla **diagnale** sono quelle che entrambi i modelli hanno selezionato appartenere ai singoli cluster.
Se vedi hai indicato con i numeri le singole variabili

![image](https://user-images.githubusercontent.com/18244055/232041959-1aed6d02-3f41-4676-b8d6-cc81a35d1186.png)

Per avere il nome delle variabili lo trovi nel grafico affianco a destra:

![image](https://user-images.githubusercontent.com/18244055/232041994-3a8b7fc9-515e-41d4-b081-388640d619d1.png)

Vedi 0 è la variabile n_pp 

**Selezione Migliori variabili postBorutaShap non correlate**
BorutaShap come altri metodi di selezione delle features ti restituisce un indice di importana delle features .Quello che bisogna fare adesso è selezionare le variabili non correlate mantenendo ordine di importtanza.
Questo è l’output di borutashap:

![image](https://user-images.githubusercontent.com/18244055/232042073-57b632d7-0cea-4aba-bc64-aae96c063527.png)
 

```
def corr_importance(Boruta_shap, trian_test):
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np
    # escludo le variabili categoriche
    dropColsCateg = variabili_categoriche =[nome for nome, tipo in trian_test.dtypes if tipo =='string']
    df = Boruta_shap.filter(F.col('Decision').isin(['Accepted','Tentative']))\
                    .filter(F.col('Features').isin(dropColsCateg) ==False)

    #Seleziono le sole variabili importanti 
    migliori_features = df.select('Features').rdd.map(lambda row : row[0]).collect()
    df_per_corr = trian_test.select(*migliori_features)
```


Ho selezionato le sole variabili con Decision = 'Accepted','Tentative'

```
threshold = 0.85
target = 'label'
limitD = df.toPandas()
limitD.sort_values(by=['Median_Imp'],ascending=False,inplace = True)
lista = [i for i in limitD.Features]

dfOrderColumns = df_per_corr.select(lista).toPandas()

corr_matrix = dfOrderColumns.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(np.bool))
to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
listakeep = [x for x in lista if x not in to_drop]

plt.figure(figsize=(40,20))
sns.heatmap(corr_matrix, cmap="Greens")
plt.tight_layout()
plt.show()

 return trian_test.select([target] + dropColsCateg + listakeep + ['train'])
```

Ho scelto una soglia > 0.85 se sono correlate più del 0.85 vengno escluse ed ordinate per 'Median_Imp'
Mi sono fatto plottare la matrice di correlazione:

![image](https://user-images.githubusercontent.com/18244055/232042224-208c4c4f-69df-41b8-b0d5-927f33cca24a.png)
 
E’ fatto restituire il dataframes finale con le variabili numeriche selezionate ,più le categoriche e la variabile target ed in più il flag train valorizzato a 1 e 0 per poi dividere nel modello il tran dal test.
L’output lo metti nel modello.

**Advanced Permutation Variable selection**

Testo:https://towardsdatascience.com/advanced-permutation-importance-to-explain-predictions-ead7de26eed4
GitHub:https://github.com/cerlymarco/MEDIUM_NoteBook/blob/master/Advanced_Perm_Importance/Advanced_Perm_Importance.ipynb
L'interpretazione del Machine Learning è un campo di ricerca attivo che coinvolge tutte le tecniche utili a fornire previsioni più informative. I modelli predittivi hanno fama di essere considerati strumenti black-box ottimizzati solo per massimizzare le prestazioni. La precisione è importante ma, nella maggior parte dei casi aziendali, esaminare il motivo per cui un modello di machine learning prende una decisione si rivela cruciale.
Quindi un buon compromesso consiste nel fornire buone prestazioni insieme a uno strumento per controllare le previsioni. Siamo interessati ai framework che mostrano quanto alcune caratteristiche influiscano sui valori previsti. Praticamente stiamo facendo inferenza sul nostro modello, seguendo alcune euristiche, e poi proviamo a mettere tutte le informazioni all'interno di una tabella o meglio in un fantastico grafico.
Quando cerchiamo di spiegare l'output di qualsiasi modello di machine learning, dovremmo prendere in considerazione un aspetto cruciale. L'interpretazione potrebbe non risultare in una spiegazione. L'adozione delle ultime tecniche nel campo o la produzione dei grafici più belli può essere inutile se le persone non hanno conoscenze adeguate per capirlo. Questo è il caso se dobbiamo mostrare i risultati alla business unit. Un grafico sovraccarico o l'utilizzo di alcuni indici complessi, non comprensibili a tutti, rendono il nostro lavoro non spiegabile.
In questo post, forniamo alcuni report grafici per spiegare l'output dei modelli di machine learning. Sfruttiamo la semplicità e l'adattabilità dell'importanza della permutazione per fornire diversi report grafici, che possono anche essere confrontati con i risultati ottenuti con l'approccio SHAP.
Importiamoci le librerie

```
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm

from sklearn.linear_model import *
from sklearn.datasets import fetch_openml, fetch_california_housing
```

Adesso ci importiamo una serie di funzioni utili
```
### UTILITY FUNCTION FOR FEATURES PERMUTATION IMPORTANCE ###

def permut_features_importance(
    model, X, y, 
    loss_fun, n_repeats=10,
    seed=None, columns_name=None
):
    
    X = np.asarray(X)
    assert X.ndim == 2
    
    y = np.asarray(y)
    assert y.ndim < 2
    
    if seed is not None:
        np.random.seed(seed)
    
    if columns_name is not None:
        assert len(columns_name) == X.shape[-1]
    else:
        columns_name = np.arange(X.shape[-1])
        
    error = loss_fun(model, X, y)
    features_imp = {}
    std_features_imp = {}     
        
    for col in tqdm(range(X.shape[-1])):
        
        _importance = []
        for _ in range(n_repeats):
            
            _X = np.copy(X)
            _X[:,col] = np.random.permutation(_X[:,col])
            _importance.append(loss_fun(model, _X, y) - error)
                
        features_imp[columns_name[col]] = np.mean(_importance)
        std_features_imp[columns_name[col]] = np.std(_importance)
                
    return features_imp, std_features_imp
```

```
### UTILITY FUNCTION FOR SAMPLES PERMUTATION IMPORTANCE ###

def permut_sample_importance(
    model, X, y, 
    loss_fun, n_repeats=10,
    alpha=None, seed=None, columns_name=None
):
    
    X = np.asarray(X)
    assert X.ndim == 2
    
    y = np.asarray(y)
    assert y.ndim < 2
    
    if alpha is not None:
        assert alpha > 0 and alpha < 1
        
    if seed is not None:
        np.random.seed(seed)
        
    if columns_name is not None:
        assert len(columns_name) == X.shape[-1]
    else:
        columns_name = np.arange(X.shape[-1])
    
    dist_error = loss_fun(model, X, y, normalize=False)
    sample_imp = {}
    
    for col in tqdm(range(X.shape[-1])):
      
        _importance = []
        for _ in range(n_repeats):
        
            _X = np.copy(X)
            _X[:,col] = np.random.permutation(_X[:,col])
            dist_error_perm = loss_fun(model, _X, y, normalize=False)
            _importance.append(dist_error_perm - dist_error)
        
        if alpha is None:
            sample_imp[columns_name[col]] = np.quantile(
                np.asarray(_importance), 
                q = 0.5, axis = 0)
        else:
            sample_imp[columns_name[col]] = np.quantile(
                np.asarray(_importance), 
                q = [alpha/2, 0.5, 1-alpha/2], axis = 0).T
            
    return sample_imp
```

```
### LOSS FUNCTIONS ###

def mse(model, X, true, normalize=True): 
    
    if normalize:
        return np.mean(np.square(true - model.predict(X)))
    else:
        return np.square(true - model.predict(X)) 

def crossentropy(model, X, true, normalize=True):
    
    def _entropy(true, pred): return -(true * np.log(pred))
    
    true = np.asarray(true)
    classes = np.unique(true)
    pred_proba = model.predict_proba(X)
    pred_proba = pred_proba.clip(1e-5, 1 - 1e-5)
    
    c_entropy = np.zeros_like(true, dtype='float64')
    for c,cls in enumerate(classes):
        true_cls = (true == cls).astype(int)
        c_entropy += _entropy(true_cls, pred_proba[:,c])
    
    if normalize:
        return c_entropy.mean()
    else:
        return c_entropy
```

```
### UTILITY FUNCTIONS TO SUMMARIZE THE EFFECTS OF ALL THE FEATURES ###

def importance_heatmap(
    imp_values, X, n_bins=5
):
    
    imp_values = np.asarray(imp_values)
    sort_cols = np.argsort(np.mean(np.abs(imp_values), axis=0))[::-1]
    imp_values = imp_values[:,sort_cols]
    X = np.asarray(X)
    X = X[:,sort_cols]
    
    count, bins = np.histogram(imp_values, bins=n_bins)
    bins_inds = np.digitize(imp_values, bins[:-1])
    heatmap = np.zeros((imp_values.shape[1], n_bins)) *np.nan

    for c in range(imp_values.shape[1]):

        _ndx = np.argsort(bins_inds[:,c])
        _id, _pos, g_count  = np.unique(bins_inds[_ndx,c], 
                                        return_index=True, 
                                        return_counts=True)
        g_sum = np.add.reduceat(X[_ndx,c], _pos)
        g_mean = g_sum / g_count
        _id -= 1
        
        heatmap[np.ix_([c],_id)] = g_mean
        
        nan = np.isnan(heatmap[c])
        not_nan = np.logical_not(nan)
        interpolated = np.interp(nan.nonzero()[0], not_nan.nonzero()[0], g_mean)
        heatmap[np.ix_([c],nan)] = interpolated
        
    return heatmap, bins, sort_cols

def plot_importance_heatmap(
    imp_values, X, 
    n_bins=5, max_display=20, 
    feat_name=None
):
    
    heatmap, bins, sort_cols = importance_heatmap(imp_values, X, n_bins=n_bins)
    max_display = min(sort_cols.shape[0], max_display)
    heatmap = heatmap[:max_display]
    masks = np.asarray([np.arange(max_display)]*n_bins).T
    null = np.argmin(np.abs(bins))
    
    for m in range(masks.shape[0]):
        plt.imshow(np.ma.masked_array(heatmap, masks != m), cmap='plasma')
    
    if feat_name is None:
        feat_name = [f"feat_{c}" for c in sort_cols]
    else:
        feat_name = [feat_name[c] for c in sort_cols]
    
    plt.yticks(range(max_display), feat_name[:max_display])
    plt.colorbar(ticks=[-1], aspect=50, label='Feature values')
    plt.axvline(null, c='lime', linestyle='--')
    plt.xticks([0, null, n_bins-1], ['negative', 'null', 'positive'])
    plt.ylabel('Features (sorted by importance)')
    plt.xlabel('Permutation values (impact on model output)')
```
```
### UTILITY FUNCTIONS TO SUMMARIZE THE EFFECTS OF A FEATURE ON ALL THE CLASSES ###

def importance_heatmap_label(
    imp_values, X, y, n_bins=5
):
    
    imp_values = np.asarray(imp_values)
    y = np.asarray(y).ravel()
    X = np.asarray(X)
    
    labels = np.unique(y)
    count, bins = np.histogram(imp_values, bins=n_bins)
    bins_inds = np.digitize(imp_values, bins[:-1])
    heatmap = np.zeros((labels.shape[0], n_bins)) *np.nan

    for l,label in enumerate(labels):

        _ndx = np.argsort(X[y == label])
        _id, _pos, g_count  = np.unique(bins_inds[_ndx], 
                                        return_index=True, 
                                        return_counts=True)
        g_sum = np.add.reduceat(X[_ndx], _pos)
        g_mean = g_sum / g_count
        _id -= 1
        
        heatmap[np.ix_([l],_id)] = g_mean
        
        nan = np.isnan(heatmap[l])
        not_nan = np.logical_not(nan)
        interpolated = np.interp(nan.nonzero()[0], not_nan.nonzero()[0], g_mean)
        heatmap[np.ix_([l],nan)] = interpolated
        
    return heatmap, bins

def plot_importance_target_heatmap(
    imp_values, X, y,
    n_bins=5
):
    
    labels = np.unique(y)
    heatmap, bins = importance_heatmap_label(imp_values, X, y, n_bins=n_bins)
    null = np.argmin(np.abs(bins))

    plt.imshow(heatmap, cmap='plasma')
    plt.yticks(range(labels.shape[0]), labels)
    plt.colorbar(ticks=[-1], aspect=50, label='Feature values')
    plt.axvline(null, c='lime', linestyle='--')
    plt.xticks([0, null, n_bins-1], ['negative', 'null', 'positive'])
    plt.ylabel('Classes')
    plt.xlabel('Permutation values (impact on model output)')
```

**Classificazione**

```
### READ DATA AND FIT A SIMPLE MODEL ###

X, y = fetch_openml(name='wine-quality-red', return_X_y=True, as_frame=True)

m = LogisticRegression(C=10, max_iter=10_000)
m.fit(X,y)

error = crossentropy(m, X, y)
error
```

**0.9223579236061835**

Adesso creiamo e plottiamo le feature importance per permutazione

```
### COMPUTE FEATURES PERMUTATION IMPORTANCE ###

feat_imp_diz = permut_features_importance(m, X, y, loss_fun=crossentropy, n_repeats=100, 
                                          columns_name=X.columns, seed=42)
feat_imp_mean, feat_imp_std = feat_imp_diz

feat_imp_mean = pd.Series(feat_imp_mean)
feat_imp_std = pd.Series(feat_imp_std)

order = feat_imp_mean.sort_values(ascending=False).index
feat_imp_mean = feat_imp_mean[order]
feat_imp_std = feat_imp_std[order]

### PLOT FEATURES PERMUTATION IMPORTANCE ###

feat_imp_mean.plot.bar(yerr=feat_imp_std)
plt.ylabel('importance')
```
![image](https://user-images.githubusercontent.com/18244055/232042793-32e3aa15-a10a-4b67-ba86-dca8eef09eca.png)



```
### COMPUTE SAMPLES PERMUTATION IMPORTANCE ###

imp_diz = permut_sample_importance(m, X, y, loss_fun=crossentropy, alpha=None, n_repeats=100, 
                                   columns_name=X.columns, seed=42)

imp_df = pd.DataFrame({c : imp_diz[c].clip(*np.quantile(imp_diz[c], [0.05,0.95])) for c in imp_diz})
order = imp_df.columns[np.argsort(np.mean(np.abs(imp_df), axis=0))]
imp_df = imp_df[order]
imp_df.head()
```
![image](https://user-images.githubusercontent.com/18244055/232042887-2aec2a3c-3a38-4262-a775-0d33585cb8b0.png)

 
```
### PLOT SAMPLE PERMUTATION IMPORTANCE SCORES ###
plt.figure(figsize=(13,6))
plt.violinplot(dataset = imp_df.values, vert = False)
plt.yticks(range(1,imp_df.shape[1]+1), imp_df.columns); plt.xlabel('importance')
np.set_printoptions(False)
```

![image](https://user-images.githubusercontent.com/18244055/232042955-04821e51-6a82-453c-b2d7-56de921e7882.png)


```
## PLOT IMPORTANCE FOR SINGLE OBSEVATION ###
sns.heatmap(imp_df.iloc[[-1]], cmap = 'plasma')
```

![image](https://user-images.githubusercontent.com/18244055/232043000-c75debdb-0467-4bcb-8a52-1565cb369795.png)
 
```
### SUMMARIZE THE EFFECTS OF ALL THE FEATURES ###
plt.figure(figsize=(15,6))
plot_importance_heatmap(imp_df, X, n_bins=20, feat_name=imp_df.columns)
```

![image](https://user-images.githubusercontent.com/18244055/232043048-9ba7c25e-62a8-46c5-a443-373d6c398bdc.png)

 
```
### SUMMARIZE THE EFFECTS OF A FEATURE ON ALL THE CLASSES ###

plt.figure(figsize=(15,4))

col = 'volatile_acidity'
plt.title(f"condition by {col}")
plot_importance_target_heatmap(imp_df[col], X[col], 
                               m.predict(X), n_bins=10)

```

![image](https://user-images.githubusercontent.com/18244055/232043123-c531e967-840c-4c7a-849b-f44bda264a81.png)

Ad esempio, bassi valori di acidità volatile hanno un grande impatto sulle etichette 3 e 4, mentre per le etichette 7, 6 e 5 valori elevati di acidità hanno un grande impatto.
Importante hai dei grafici di interazione visti nello stesso gith per la regressione ,che hai riportato nel documento 04_Feature_Selection della Regression .Prova a rigarli per la classificazione
La stessa rappresentazione può essere calcolata in 2D per visualizzare anche le interazioni tra le caratteristiche o tra le caratteristiche e il target.
Interazione tra due variabili

```
### PLOT IMPORTANCE FOR OBSEVATIONS WITH INTERACTIONS BETWEEN COLUMNS ###

plt.scatter(X['Longitude'], X['Latitude'], c=imp_df['Longitude'], cmap='plasma')
plt.xlabel('Longitude'); plt.ylabel('Latitude')
plt.colorbar()

```
![image](https://user-images.githubusercontent.com/18244055/232043211-17ca2f4d-23d4-4ad1-83fc-6b1c51b43167.png)

Interazione con variabile target y è la variabile target

```
### PLOT IMPORTANCE FOR OBSEVATIONS WITH INTERACTIONS BETWEEN COLUMNS ###

plt.scatter(X['Longitude'], y, c=imp_df['Longitude'], cmap='plasma')
plt.xlabel('Longitude'); plt.ylabel(y.name)
plt.colorbar()
```
![image](https://user-images.githubusercontent.com/18244055/232043299-cf866173-fd98-4ef0-b56a-4544d23061c8.png)
 
Altra iterazione con variabile target
```
### PLOT IMPORTANCE FOR OBSEVATIONS WITH INTERACTIONS BETWEEN COLUMNS ###

plt.scatter(X['MedInc'], y, c=imp_df['MedInc'], cmap='plasma')
plt.xlabel('MedInc'); plt.ylabel(y.name)
plt.colorbar()
```
![image](https://user-images.githubusercontent.com/18244055/232043361-ac77f7ad-6efd-4c1a-92e2-be4be53a7c45.png)

**Shap Feature Selection**

Testo: https://towardsdatascience.com/shap-for-feature-selection-and-hyperparameter-tuning-a330ec0ea104
GitHub:https://github.com/cerlymarco/MEDIUM_NoteBook/blob/master/Shap_FeatureSelection/Shap_FeatureSelection.ipynb
Utilizza la seguente libreria

__pip install --upgrade shap-hypetune

in github: https://github.com/cerlymarco/shap-hypetune

Per poterlo utilizzare in Foundry mi sono copiato tutto il codice che è presente 
https://github.com/cerlymarco/shap-hypetune

![image](https://user-images.githubusercontent.com/18244055/232043865-0f8fd465-0006-46af-91c1-c671fe2603af.png)
 
L’ho salvata in questo file
 
![image](https://user-images.githubusercontent.com/18244055/232043914-9ef8aa35-58e0-4bb2-ab50-3aa765d6324e.png)

Quello che contiene lo metti alla fine dopo **return**.
Ho fatto due cose ho installato queste versioni:

![image](https://user-images.githubusercontent.com/18244055/232044279-e56bc543-ef13-4abf-af39-02437efc2903.png)
![image](https://user-images.githubusercontent.com/18244055/232044293-4687536f-408b-4266-98fe-16f63878a8e1.png)

 
Questa libreria si usa con modelli LightGBM e Xgboost,hai i due esempi:

![image](https://user-images.githubusercontent.com/18244055/232044330-4deec3bf-2238-43b8-9cc0-15673d206eff.png)
 
mi da ogni tanto questo errore: 
![image](https://user-images.githubusercontent.com/18244055/232044378-a35f3c55-e58c-40e7-89d0-d34ff21375a1.png)

 
Riavvia lo sparkcontext o aspetta qualche minuto prima di far rigirare.Non far girare più workbook contenete la stessa o diverse modalità di selzione 

Boruta o BorutaShap.

Vedremo 6 esempi:
* BORUTA
* BORUTA SHAP
* RECURSIVE FEATURE ELIMINATION (RFE)
* RECURSIVE FEATURE ELIMINATION (RFE) SHAP
* RECURSIVE FEATURE ADDITION (RFA) 
* RECURSIVE FEATURE ADDITION (RFA) SHAP
Importante per usare le varibili categoriche le devi trasformare in type category invece di object.Basta questo per poter usare queste variabili in questa libreria che poi è quello che fai con LightGBM e XGboost per poterle usare nel modello.
Importante: parto dal dataset del modello del Compact a cui ho eliminato le variabili con pù dell’80% di missing, con valori univoci,una prima selezione delle variabili e non correlate.Ho fatto questo per ridurre i tempi di lavorazione.Il modo utilizzato lo trovi nel documento 00_Modello_Base.Questo è il dataset da cui parto

![image](https://user-images.githubusercontent.com/18244055/232044599-a6b5f116-1482-4c65-a4a8-e49612523bc7.png)
 
La prima cosa da fare è mettere la classe  ![image](https://user-images.githubusercontent.com/18244055/232044631-34f4a6e8-d7cc-465c-83d2-17b625802f10.png)
 dopo il return.Questo metodo seleziona poche variabili in alcuni casi 1 sola variabile.

Tutti sanno (o possono facilmente capire) come funziona un'eliminazione ricorsiva di features. Si adatta ricorsivamente a un algoritmo supervisionato considerando insiemi di features  più piccoli. Dove le features escluse sono quelle considerate meno importanti in base alla grandezza di alcuni pesi (ad esempio, i coefficienti dei modelli lineari o le caratteristiche delle caratteristiche per i modelli ad albero).
Boruta, come RFE, è una tecnica basata su wrapper per la selezione delle features. È meno conosciuto ma altrettanto potente. L'idea alla base di Boruta è davvero semplice. Dato un set di dati tabulare, adattiamo iterativamente un algoritmo supervisionato (generalmente un modello basato su albero) su una versione estesa dei dati. La versione estesa, in ogni iterazione, è composta dai dati originali con allegata orizzontalmente una copia di colonne mescolate. Manteniamo solo le features che in ogni iterazione:
* hanno un'importanza maggiore rispetto al meglio delle features mescolate;
* sono migliori del previsto rispetto al caso casuale (usando una distribuzione binomiale).
Sia RFE che Boruta utilizzano un algoritmo di apprendimento supervisionato che fornisce una classifica di importanza delle features. Questo modello è il fulcro di entrambe le tecniche perché giudica la bontà di ogni features. Qui potrebbero sorgere problemi. Il metodo standard dell'importanza delle features degli alberi decisionali tende a sovrastimare l'importanza delle variabili ad alta frequenza o ad alta cardinalità. Per Boruta e RFE ciò potrebbe comportare una selezione errata delle features.


**BORUTA **

Ecco l’esempio che ho fatto in Foundry per la ricerca delle migliori feature 
```
def Boruta(pre_1):
    from sklearn.model_selection import train_test_split
    import lightgbm as lgb
    import numpy as np
    import matplotlib.pyplot as plt 
    from sklearn.metrics import roc_auc_score
    import pandas as pd
    variabili_categoriche =[nome for nome, tipo in pre_1.dtypes if tipo =='string']
    df = get_schema2(pre_1).drop(*variabili_categoriche)
    df_one = df.filter(F.col('label') == 1)
    df_due = df.filter(F.col('label') == 0).limit(100000)
    df = df_one.unionByName(df_due) 

    df = df.toPandas()
    schema = get_schema(df)
    df = df.astype(schema, copy=False)
    y = df['label']
    df_ = df.drop('label', axis=1)

    param_grid = {
        'learning_rate': [0.2]
    }

    def AUC(y_true, y_hat):
        return 'auc', roc_auc_score(y_true, y_hat), True

    lgbm = lgb.LGBMClassifier()

    n_trials = 5
    supports = np.zeros((df.shape[1]-1,))

    for i in range(n_trials):
        print("----- TRIAL {} -----".format(i+1))
        X_train, X_valid, y_train, y_valid = train_test_split(
            df_, y, test_size=0.5, shuffle=True, random_state=i)
        model = BoostBoruta(lgbm, perc=100, alpha=0.05, max_iter=100, param_grid=param_grid, greater_is_better=True, verbose=-1)
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], early_stopping_rounds=50)
        supports += model.support_.astype(int)

    my_data ={
        'features': df_.columns,
        'select': supports
    }

    ll = pd.DataFrame(my_data)
    
    import seaborn as sns
    pp = ll.sort_values(by=['select'], ascending=False).iloc[:50] # se ti vedi dal datframes finale se hai più di 50 variabili selezionate aumenta il numero 
    f, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(x="select", y="features", data=pp, color='slateblue')
    ax.set_yticks([x + 0.5 for x in list(range(pp['features'].shape[0]))])
    ax.set_yticklabels(list(pp['features']), size = int(200 /pp['features'].shape[0])); #200 se ti rendi conto che le colonne che si leggono sono troppo piccole aumenta o diminuisci questo valore
    ax.set_title('Metodo di Selezione Boruta')
    plt.tight_layout()
    plt.show()

    return spark.createDataFrame(ll)
```

**Importante** :non ho potuto usare tutti i record ho dovuto limitarmi a 100000 zeri ,perche altrimenti va in outofmemoery ed in più ci mette ore a girare
Mi restituisce il dataframe spark con l’importanza delle feature ,se vedi ho messo 5 folds
 
Dove hai 5 per tutte e 5 le folds la variabile è importante, se hai 3 in 3 folds è stata importante in 2 no con 0 in nessuna fold.Ho anche plottato le prime 50 variabili che compaiono di più:

![image](https://user-images.githubusercontent.com/18244055/232045494-0987bea8-7d45-4e2e-83c9-e544950a4727.png)


Sull’asse delle x hai le 5 fold e le variabili che maggiormente sono importanti per più fold.
Ho anche applicato un modello usando le variabili che almeno per una fold sono importanti:

```
def mod_1(pre_1, Boruta):
    from sklearn.model_selection import train_test_split
    import lightgbm as lgb
    import numpy as np
    import matplotlib.pyplot as plt 
    from sklearn.metrics import roc_auc_score
    var_selezionate = Boruta.filter(F.col('select') > 0).toPandas()
    var_selezionate = var_selezionate['features'].tolist()
    variabili_categoriche =[nome for nome, tipo in pre_1.dtypes if tipo =='string'] 
    var_selezionate = ['label'] + var_selezionate + variabili_categoriche

    df = get_schema2(pre_1).select(*var_selezionate).drop('hh_key')
    
    df = df.toPandas()
    schema = get_schema(df)
    df = df.astype(schema, copy=False)
    y = df['label']
    df = df.drop('label',axis=1)
    print(df.info())
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=42, stratify = y)
    model = lgb.LGBMClassifier(n_estimators=100, learning_rate = 0.05,class_weight = 'balanced', verbose = -1)
    model.fit(X_train, y_train,eval_set=[(X_train, y_train),(X_test, y_test)],early_stopping_rounds=20)

    y_train_prob = model.predict_proba(X_train)[:, 1]
    y_test_prob = model.predict_proba(X_test)[:, 1]
    y_test_pred = model.predict(X_test)
    y_train_pred = model.predict(X_train) 
    plot_metric(model, y_test, y_test_prob, y_test_pred)
    import pandas as pd
    df = y_test.to_frame()
    df['prob'] = y_test_prob
    df['predict'] = y_test_pred

    return spark.createDataFrame(df)
```
![image](https://user-images.githubusercontent.com/18244055/232045562-ebe9f41a-3c33-4213-bc8d-7b5fcc03f085.png)

Ho un AUC del 73%.

**BORUTA  - SHAP**
Adesso usimao la variante con Boruta-shap:

```
def boruta_shap(pre_1):
    from sklearn.model_selection import train_test_split
    import lightgbm as lgb
    import numpy as np
    import matplotlib.pyplot as plt 
    from sklearn.metrics import roc_auc_score
    import pandas as pd
    variabili_categoriche =[nome for nome, tipo in pre_1.dtypes if tipo =='string']
    df = get_schema2(pre_1).drop(*variabili_categoriche)
    df_one = df.filter(F.col('label') == 1)
    df_due = df.filter(F.col('label') == 0).limit(100000)
    df = df_one.unionByName(df_due) 

    df = df.toPandas()
    schema = get_schema(df)
    df = df.astype(schema, copy=False)
    
    y = df['label']
    df_ = df.drop('label', axis=1)

    param_grid = {
        'learning_rate': [0.5]
    }

    def AUC(y_true, y_hat):
        return 'auc', roc_auc_score(y_true, y_hat), True

    lgbm = lgb.LGBMClassifier(random_state=0, n_jobs=-1)

    n_trials = 5
    supports = np.zeros((df.shape[1]-1,))

    for i in range(n_trials):

        print("----- TRIAL {} -----".format(i+1))
        X_train, X_valid, y_train, y_valid = train_test_split(df_, y, test_size=0.5, shuffle=True, random_state=i)
        model = BoostBoruta(lgbm, max_iter=100, perc=100, param_grid=param_grid,importance_type='shap_importances', train_importance=False)
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], early_stopping_rounds=50, verbose=-1)
        supports += model.support_.astype(int)

    my_data = {
        'features': df_.columns,
        'select': supports
    }

    ll = pd.DataFrame(my_data)
 

    import seaborn as sns
    pp = ll.sort_values(by=['select'], ascending=False).iloc[:50] # se ti vedi dal datframes finale se hai più di 50 variabili selezionate aumenta il numero 
    f, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(x="select", y="features", data=pp, color='slateblue')
    ax.set_yticks([x + 0.5 for x in list(range(pp['features'].shape[0]))])
    ax.set_yticklabels(list(pp['features']), size = int(200 /pp['features'].shape[0])); #200 se ti rendi conto che le colonne che si leggono sono troppo piccole aumenta o diminuisci questo valore
    ax.set_title('Metodo di Selezione Boruta')
    plt.tight_layout()
    plt.show()

    return spark.createDataFrame(ll)
```

Anche in questo caso ho usato 5 folds (iterazioni) .
L’output mi dice l’importanza di ciascuna variabile in quante fold è importante

![image](https://user-images.githubusercontent.com/18244055/232045799-7da9cf55-527c-4ad6-9a9c-411f81b457b5.png)
 
Ho anche plottato le prime 50 

![image](https://user-images.githubusercontent.com/18244055/232045863-e248297b-1cc1-43c4-8532-223b1318ceea.png)

**Importante** :non ho potuto usare tutti i record ho dovuto limitarmi a 100000 zeri, perchè altrimenti va in outofmemoery ed in più ci mette ore a girare
Anche in questo caso ho creato un modello con le variabili che sono state almeno una volta importante:
```
def mod_1_1(pre_1, boruta_shap):
    from sklearn.model_selection import train_test_split
    import lightgbm as lgb
    import numpy as np
    import matplotlib.pyplot as plt 
    from sklearn.metrics import roc_auc_score
    var_selezionate = boruta_shap.filter(F.col('select') > 0).toPandas()
    var_selezionate = var_selezionate['features'].tolist()
    variabili_categoriche =[nome for nome, tipo in pre_1.dtypes if tipo =='string'] 
    var_selezionate = ['label'] + var_selezionate + variabili_categoriche

    df = get_schema2(pre_1).select(*var_selezionate).drop('hh_key')
    
    df = df.toPandas()
    schema = get_schema(df)
    df = df.astype(schema, copy=False)
    y = df['label']
    df = df.drop('label',axis=1)
    print(df.info())
    
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=42, stratify = y)
    model = lgb.LGBMClassifier(n_estimators=100, learning_rate = 0.05,class_weight = 'balanced', verbose = -1)
    model.fit(X_train, y_train,eval_set=[(X_train, y_train),(X_test, y_test)],early_stopping_rounds=20)

    y_train_prob = model.predict_proba(X_train)[:, 1]
    y_test_prob = model.predict_proba(X_test)[:, 1]
    y_test_pred = model.predict(X_test)
    y_train_pred = model.predict(X_train) 
    plot_metric(model, y_test, y_test_prob, y_test_pred)
    import pandas as pd
    df = y_test.to_frame()
    df['prob'] = y_test_prob
    df['predict'] = y_test_pred

    return spark.createDataFrame(df)
```
 
![image](https://user-images.githubusercontent.com/18244055/232045971-7c6d4dd6-7ab5-42c6-bfad-21a08893be30.png)

Come Auc ho ottenuto 73,1% ,meglio di prima

**BORUTA - RFE**

Adesso usiamo il metodo Boruta-RFE

```
def bost_RFE(pre_1):
    from sklearn.model_selection import train_test_split
    import lightgbm as lgb
    import numpy as np
    import matplotlib.pyplot as plt 
    from sklearn.metrics import roc_auc_score
    import pandas as pd

    variabili_categoriche =[nome for nome, tipo in pre_1.dtypes if tipo =='string']
    df = get_schema2(pre_1).drop(*variabili_categoriche)
    df_one = df.filter(F.col('label') == 1)
    df_due = df.filter(F.col('label') == 0).limit(100000)
    df = df_one.unionByName(df_due)
    df = df.toPandas()
    schema = get_schema(df)
    df = df.astype(schema, copy=False)
    y = df['label']
    df_ = df.drop('label', axis=1)

    #Hyperparameters Tuning
    param_grid = {
        'learning_rate': [0.2],
        'num_leaves': [25],
        'max_depth': [10]
    }

    def AUC(y_true, y_hat):
        return 'auc', roc_auc_score(y_true, y_hat), True

    lgbm = lgb.LGBMClassifier(random_state=0, n_jobs=-1)

    n_trials = 5

    supports = np.zeros((df.shape[1]-1,))

    for i in range(n_trials):

        print("----- TRIAL {} -----".format(i+1))

        X_train, X_valid, y_train, y_valid = train_test_split(
            df_, y, test_size=0.5, shuffle=True, random_state=i)

        model = BoostRFE(lgbm, param_grid=param_grid,min_features_to_select=1, step=1)
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)],eval_metric=AUC, early_stopping_rounds=50, verbose=0)

        supports += model.support_.astype(int)

    my_data ={
        'features': df_.columns,
        'select': supports
    }

    ll = pd.DataFrame(my_data)
    

    import matplotlib.pyplot as plt 
    pp = ll.sort_values(by=['select'], ascending=False).iloc[:50] # se ti vedi dal datframes finale se hai più di 50 variabili selezionate aumenta il numero 
    f, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(x="select", y="features", data=pp, color='slateblue')
    ax.set_yticks([x + 0.5 for x in list(range(pp['features'].shape[0]))])
    ax.set_yticklabels(list(pp['features']), size = int(200 /pp['features'].shape[0])); #200 se ti rendi conto che le colonne che si leggono sono troppo piccole aumenta o diminuisci questo valore
    ax.set_title('Metodo di Selezione RFE')
    plt.tight_layout()
    plt.show()
    
    return spark.createDataFrame(ll)
```

Questo metodo non sembra funzionare benissimo mi restituisce solo poche variabili che hanno suoerato un solo folds
 
![image](https://user-images.githubusercontent.com/18244055/232046083-f2fa5a02-04d7-4669-9efb-c7a48fdeb704.png)

Ecco il grafico:
 
![image](https://user-images.githubusercontent.com/18244055/232046102-d45ebda5-c82d-4672-bf11-866d33674a93.png)



**BORUTA SHAP - RFE**

Adesso usiamo Boruta shap -rfe
```
def bost_RFE_shap(pre_1):
    from sklearn.model_selection import train_test_split
    import lightgbm as lgb
    import numpy as np
    import matplotlib.pyplot as plt 
    from sklearn.metrics import roc_auc_score
    import pandas as pd
    variabili_categoriche =[nome for nome, tipo in pre_1.dtypes if tipo =='string']
    df = get_schema2(pre_1).drop(*variabili_categoriche)
    df_one = df.filter(F.col('label') == 1)
    df_due = df.filter(F.col('label') == 0).limit(100000)
    df = df_one.unionByName(df_due)
    df = df.toPandas()

    schema = get_schema(df)
    df = df.astype(schema, copy=False)
    y = df['label']
    df_ = df.drop('label', axis=1)
    #Hyperparameters Tuning
    param_grid = {
        'learning_rate': [0.2]
    }

    def AUC(y_true, y_hat):
        return 'auc', roc_auc_score(y_true, y_hat), True

    lgbm = lgb.LGBMClassifier( random_state=0, n_jobs=-1)
    n_trials = 5
    supports = np.zeros((df.shape[1]-1,))
    for i in range(n_trials):

        print("----- TRIAL {} -----".format(i+1))

        X_train, X_valid, y_train, y_valid = train_test_split(
            df_, y, test_size=0.5, shuffle=True, random_state=i)
        model = BoostRFE(lgbm, param_grid=param_grid,importance_type='shap_importances',min_features_to_select=1, step=1)
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)],eval_metric=AUC, early_stopping_rounds=50, verbose=0)
        supports += model.support_.astype(int)
    my_data ={
        'features': df_.columns,
        'select': supports
    }

    ll = pd.DataFrame(my_data)
  
    pp = ll.sort_values(by=['select'], ascending=False).iloc[:50] # se ti vedi dal datframes finale se hai più di 50 variabili selezionate aumenta il numero 
    f, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(x="select", y="features", data=pp, color='slateblue')
    ax.set_yticks([x + 0.5 for x in list(range(pp['features'].shape[0]))])
    ax.set_yticklabels(list(pp['features']), size = int(200 /pp['features'].shape[0])); #200 se ti rendi conto che le colonne che si leggono sono troppo piccole aumenta o diminuisci questo valore
    ax.set_title('Metodo di Selezione Boruta')
    plt.tight_layout()
    plt.show()

    return spark.createDataFrame(ll)

```

Anche in questo caso vengono scelte poche varabili:

![image](https://user-images.githubusercontent.com/18244055/232046214-3cce43a8-a8f7-412c-ae19-c067fb3f48ac.png)

 
Ecco il grafico
 
![image](https://user-images.githubusercontent.com/18244055/232046237-9c9abd57-1ab9-4275-9c08-f28f676b1407.png)


**BORUTA -RFA**

Adesso usiamo boruta-rfa
```
def bost_RFA( pre_1):
    from sklearn.model_selection import train_test_split
    import lightgbm as lgb
    import numpy as np
    import matplotlib.pyplot as plt 
    from sklearn.metrics import roc_auc_score
    import pandas as pd
    variabili_categoriche =[nome for nome, tipo in pre_1.dtypes if tipo =='string']
    df = get_schema2(pre_1).drop(*variabili_categoriche)
    df_one = df.filter(F.col('label') == 1)
    df_due = df.filter(F.col('label') == 0).limit(100000)
    df = df_one.unionByName(df_due)
    df = df.toPandas()
    schema = get_schema(df)
    df = df.astype(schema, copy=False)
    y = df['label']
    df_ = df.drop('label', axis=1)
    param_grid = {
        'learning_rate': [0.2],
        'num_leaves': [25],
        'max_depth': [10]
    }

    def AUC(y_true, y_hat):
        return 'auc', roc_auc_score(y_true, y_hat), True

    lgbm = lgb.LGBMClassifier(random_state=0, n_jobs=-1)

    n_trials = 5
    supports = np.zeros((df.shape[1]-1,))
    for i in range(n_trials):
        print("----- TRIAL {} -----".format(i+1))
        X_train, X_valid, y_train, y_valid = train_test_split(
            df_, y, test_size=0.5, shuffle=True, random_state=i)

        model = BoostRFA(lgbm, param_grid=param_grid,min_features_to_select=1, step=1)
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], early_stopping_rounds=100, verbose=0)
        supports += model.support_.astype(int)

    my_data ={
        'features': df_.columns,
        'select': supports
    }

    ll = pd.DataFrame(my_data)
    import matplotlib.pyplot as plt 
    pp = ll.sort_values(by=['select'], ascending=False).iloc[:50] # se ti vedi dal datframes finale se hai più di 50 variabili selezionate aumenta il numero 
    f, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(x="select", y="features", data=pp, color='slateblue')
    ax.set_yticks([x + 0.5 for x in list(range(pp['features'].shape[0]))])
    ax.set_yticklabels(list(pp['features']), size = int(200 /pp['features'].shape[0])); #200 se ti rendi conto che le colonne che si leggono sono troppo piccole aumenta o diminuisci questo valore
    ax.set_title('Metodo di Selezione RFE')
    plt.tight_layout()
    plt.show()
    return spark.createDataFrame(ll)

```

ecco l’output,ho usato 10 folds

![image](https://user-images.githubusercontent.com/18244055/232046376-cc37c13e-eb1c-487f-8020-eec137feed6f.png)


Questo metodo se vedi tende a selezionare molte variabili.Ecco il grafico:
 
![image](https://user-images.githubusercontent.com/18244055/232046399-dbc275b3-6155-4a12-8509-8cf08af33ee6.png)


**BORUTA SHAP -RFA**

```
def bost_RFa_shap(pre_1):
    from sklearn.model_selection import train_test_split
    import lightgbm as lgb
    import numpy as np
    import matplotlib.pyplot as plt 
    from sklearn.metrics import roc_auc_score
    import pandas as pd
    variabili_categoriche =[nome for nome, tipo in pre_1.dtypes if tipo =='string']
    df = get_schema2(pre_1).drop(*variabili_categoriche)
    df_one = df.filter(F.col('label') == 1)
    df_due = df.filter(F.col('label') == 0).limit(100000)
    df = df_one.unionByName(df_due)
    df = df.toPandas()
    schema = get_schema(df)
    df = df.astype(schema, copy=False)
    y = df['label']
    df_ = df.drop('label', axis=1)
    param_grid = {
        'learning_rate': [0.2],
        'num_leaves': [25],
        'max_depth': [10]
    }

    def AUC(y_true, y_hat):
        return 'auc', roc_auc_score(y_true, y_hat), True

    lgbm = lgb.LGBMClassifier(random_state=0, n_jobs=-1)

    n_trials = 10
    supports = np.zeros((df.shape[1]-1,))
    for i in range(n_trials):
        print("----- TRIAL {} -----".format(i+1))
        X_train, X_valid, y_train, y_valid = train_test_split(
            df_, y, test_size=0.5, shuffle=True, random_state=i)
        model = BoostRFA(lgbm, param_grid=param_grid,min_features_to_select=1,importance_type='shap_importances', step=1)
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], early_stopping_rounds=50, verbose=0)
        supports += model.support_.astype(int)
    my_data ={
        'features': df_.columns,
        'select': supports
    }

    ll = pd.DataFrame(my_data)
    

    import matplotlib.pyplot as plt 
    pp = ll.sort_values(by=['select'], ascending=False).iloc[:50] # se ti vedi dal datframes finale se hai più di 50 variabili selezionate aumenta il numero 
    f, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(x="select", y="features", data=pp, color='slateblue')
    ax.set_yticks([x + 0.5 for x in list(range(pp['features'].shape[0]))])
    ax.set_yticklabels(list(pp['features']), size = int(200 /pp['features'].shape[0])); #200 se ti rendi conto che le colonne che si leggono sono troppo piccole aumenta o diminuisci questo valore
    ax.set_title('Metodo di Selezione RFE')
    plt.tight_layout()
    plt.show()

    return spark.createDataFrame(ll)
```

Anche questo modello tende a selezionare più variabili:
 
![image](https://user-images.githubusercontent.com/18244055/232046544-3e55ea1d-45d7-4940-9229-0cb24d1407ca.png)

Questo metodo se vedi tende a selezionare molte variabili.Ecco il grafico:
 
![image](https://user-images.githubusercontent.com/18244055/232046578-4f1a4b06-f848-4618-95dd-95990ba86e16.png)


**Ricerca migliori parametri **

```
from __future__ import absolute_import, division, print_function, unicode_literals
from foundry_ml import Model, Stage
from io import StringIO
def shap_model_1_1(complete_2019_distinct_df):
    from sklearn.model_selection import train_test_split
    import lightgbm as lgb
    import numpy as np
    import matplotlib.pyplot as plt 
    from sklearn.metrics import roc_auc_score
    df = get_schema2(complete_2019_distinct_df).drop('modello_di_riferimento','customer_key','dt_riferimento','privacy_profilazione')\
    # per adesso elimino le variabili categoriche
    variabili_categoriche =[nome for nome, tipo in df.dtypes if tipo =='string']
    df = df.drop(*variabili_categoriche)
    df = df.toPandas()
    y = df['label']
    df = df.drop('label',axis=1)
    print(df.info())
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=42, stratify = y)
    param_grid = {
        'learning_rate': [0.2, 0.1],
        'num_leaves': [25, 35],
        'max_depth': [10, 12]
    }
    print('fitting...')
    clf_lgbm = lgb.LGBMClassifier(n_estimators=150, random_state=0, n_jobs=-1)

    ### HYPERPARAM TUNING WITH GRID-SEARCH ###

    model = BoostSearch(clf_lgbm, param_grid=param_grid)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=6,verbose=0)

    y_train_prob = model.predict_proba(X_train)[:, 1]
    y_test_prob = model.predict_proba(X_test)[:, 1]
    y_test_pred = model.predict(X_test)
    y_train_pred = model.predict(X_train) 
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_train, y_train_pred)
    cm2 = confusion_matrix(y_test, y_test_pred)
    print(cm)
    print(cm2)
    
    auc_train = roc_auc_score(y_train, y_train_prob)
    auc_val = roc_auc_score(y_test, y_test_prob)
    print(auc_train)
    print(auc_val)
    model_best_paramiter = lgb.LGBMClassifier(** model.best_params_)
    model_best_paramiter.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=6,verbose=0)

    plot_metric(model_best_paramiter, y_test, y_test_prob, y_test_pred)
    return Model(Stage(model_best_paramiter))
```
Come vedi alla fine ho riapplicato il modello lightGBM con i migliori parametri scelti 

```
model_best_paramiter = lgb.LGBMClassifier(** model.best_params_) 
```

e poi rifittato il modello ed infine salvato il modello in **foundry_ml**.

Ecco il log che ti restituisce:

![image](https://user-images.githubusercontent.com/18244055/232046852-5382a4f6-1fa1-4828-b93e-505ca0af1632.png)
 
Ed il salvataggio del modello
 
![image](https://user-images.githubusercontent.com/18244055/232046884-4dd6bd92-42db-47c8-9683-fdffd65f3236.png)


E poi in un altro woorkbook ho richiamato il modello e printato le prime 10 variabili più importanti

```
def feature_importance(complete_2019_distinct_df, shap_model_1_1):
    model = shap_model_1_1[0].model
    df = complete_2019_distinct_df.drop('modello_di_riferimento','label','customer_key','dt_riferimento','privacy_profilazione')\
    # per adesso elimino le variabili categoriche
    variabili_categoriche =[nome for nome, tipo in df.dtypes if tipo =='string']
    df = df.drop(*variabili_categoriche)

    
    df = pd.DataFrame(df.columns, model.feature_importances_)[0].reset_index()
    df = df.head(20) #prendo le prime 20 variabili più importanti
    df.columns = ['importance', 'feature']
    df.sort_values(by=['importance'],ascending=False,inplace = True)
    df['importance_normalized'] = df['importance'] / df['importance'].sum()
    df.sort_values(by=['importance_normalized'],ascending=True,inplace = True)
    plt.rcParams['font.size'] = 6
    df.plot(kind='barh',y='importance_normalized',x='feature',color='b')
    plt.title('Feature Importances')
    plt.tight_layout()
    plt.show()
    return spark.createDataFrame(df)
```
![image](https://user-images.githubusercontent.com/18244055/232046969-1f052268-8d31-4a62-9496-88005ded737b.png)

Ecco l’articolo che hai tradotto:
La selezione delle features e l'ottimizzazione degli iperparametri sono due passaggi importanti in ogni attività di machine learning. Il più delle volte aiutano a migliorare le prestazioni ma con lo svantaggio di essere dispendiose in termini di tempo. Più sono le combinazioni di parametri, o più accurato è il processo di selezione, maggiore è la durata. Questo è un limite fisico che in realtà non possiamo sconfiggere. Quello che possiamo fare è sfruttare il meglio dalla nostra pipeline. Ci troviamo di fronte a diverse possibilità, due delle più convenienti sono:
* Combina la messa a punto e la selezione delle features;
* Adottare SHAP (SHapley Additive exPlanations) per rendere l'intera procedura più generalizzabile e precisa.
Combinare il processo di ottimizzazione con la scelta ottimale delle funzionalità può essere una necessità di ogni algoritmo di selezione basato sul ranking. Una selezione del ranking consiste nell'eliminare in modo iterativo le caratteristiche meno importanti, mentre si riqualifica il modello fino al raggiungimento della convergenza. Il modello utilizzato per la selezione delle caratteristiche può differire (nella configurazione dei parametri o nel tipo) da quello utilizzato per l'adattamento finale e la previsione. Ciò può comportare prestazioni non ottimali. È il caso ad esempio di RFE (Recursive Feature Elimination) o Boruta, dove le caratteristiche, selezionate tramite un algoritmo di importanza variabile, vengono utilizzate da un altro algoritmo per l'adattamento finale.
SHAP aiuta quando eseguiamo la selezione delle caratteristiche con algoritmi basati sul ranking. Invece di utilizzare l'importanza della variabile predefinita, generata dall'aumento del gradiente, selezioniamo le migliori caratteristiche come quelle con i valori shapley più alti. Il vantaggio nell'uso di SHAP è chiaro a causa della distorsione presente nell'importanza delle funzionalità native basate sull'albero. I metodi standard tendono a sovrastimare l'importanza di variabili categoriali continue o ad alta cardinalità. Ciò rende non affidabile il calcolo dell'importanza in caso di cambiamenti di funzionalità o modifiche al numero di categorie.
Per superare queste carenze, abbiamo sviluppato shap-hypetune: un pacchetto Python per l'ottimizzazione simultanea degli iperparametri e la selezione delle funzionalità. Consente di combinare l'ottimizzazione degli iperparametri e la selezione delle funzioni in un'unica pipeline con modelli di aumento del gradiente. Supporta la ricerca sulla griglia, la ricerca casuale o la ricerca bayesiana e fornisce algoritmi di selezione delle funzioni di classificazione come Recursive Feature Elimination (RFE), Recursive Feature Addition (RFA) o Boruta. La spinta aggiuntiva consiste nell'offrire la possibilità di utilizzare l'importanza di SHAP per la selezione delle funzionalità.
In questo post, dimostriamo l'utilità di adottare shap-hypetune quando si esegue un'attività predittiva supervisionata. Cerchiamo di cercare la configurazione ottimale dei parametri mentre selezioniamo il miglior set di funzionalità con (e senza) SHAP. Il nostro esperimento è suddiviso in tre prove. Dato un set di dati in uno scenario di classificazione, per prima cosa adattiamo un LightGBM semplicemente ottimizzando il parametro. Quindi proviamo a utilizzare una RFE standard con l'importanza delle funzionalità basate su albero predefinita, ottimizzando i parametri. Infine, facciamo lo stesso ma selezionando le funzionalità con SHAP. Per rendere le cose più piccanti utilizziamo un target binario sbilanciato e alcune caratteristiche categoriali con cardinalità elevata.
Importiamoci le librerie necessarie:

```
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from lightgbm import LGBMClassifier
from shaphypetune import BoostSearch, BoostBoruta, BoostRFE

import warnings
warnings.simplefilter('ignore')
```

Adesso viene create una funyione utilissima che ti serve per valutare i modelli:

```
def binary_performances(y_true, y_prob, thresh=0.5, labels=['Positives','Negatives']):
    
    import seaborn as sns
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, auc, roc_curve
    
    shape = y_prob.shape
    if len(shape) > 1:
        if shape[1] > 2:
            raise ValueError('A binary class problem is required')
        else:
            y_prob = y_prob[:,1]
    
    plt.figure(figsize=[15,4])
    
    #1 -- Confusion matrix
    cm = confusion_matrix(y_true, (y_prob>thresh).astype(int))
    
    plt.subplot(131)
    ax = sns.heatmap(cm, annot=True, cmap='Blues', cbar=False, 
                     annot_kws={"size": 14}, fmt='g')
    cmlabels = ['True Negatives', 'False Positives',
               'False Negatives', 'True Positives']
    for i,t in enumerate(ax.texts):
        t.set_text(t.get_text() + "\n" + cmlabels[i])
    plt.title('Confusion Matrix', size=15)
    plt.xlabel('Predicted Values', size=13)
    plt.ylabel('True Values', size=13)
      
    #2 -- Distributions of Predicted Probabilities of both classes
    plt.subplot(132)
    plt.hist(y_prob[y_true==1], density=True, bins=25,
             alpha=.5, color='green',  label=labels[0])
    plt.hist(y_prob[y_true==0], density=True, bins=25,
             alpha=.5, color='red', label=labels[1])
    plt.axvline(thresh, color='blue', linestyle='--', label='Boundary')
    plt.xlim([0,1])
    plt.title('Distributions of Predictions', size=15)
    plt.xlabel('Positive Probability (predicted)', size=13)
    plt.ylabel('Samples (normalized scale)', size=13)
    plt.legend(loc="upper right")
    
    #3 -- ROC curve with annotated decision point
    fp_rates, tp_rates, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fp_rates, tp_rates)
    plt.subplot(133)
    plt.plot(fp_rates, tp_rates, color='orange',
             lw=1, label='ROC curve (area = %0.3f)' % roc_auc)
    plt.plot([0, 1], [0, 1], lw=1, linestyle='--', color='grey')
    tn, fp, fn, tp = [i for i in cm.ravel()]
    plt.plot(fp/(fp+tn), tp/(tp+fn), 'bo', markersize=8, label='Decision Point')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', size=13)
    plt.ylabel('True Positive Rate', size=13)
    plt.title('ROC Curve', size=15)
    plt.legend(loc="lower right")
    plt.subplots_adjust(wspace=.3)
    plt.show()

    tn, fp, fn, tp = [i for i in cm.ravel()]
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    F1 = 2*(precision * recall) / (precision + recall)
    results = {
        "Precision": precision, "Recall": recall,
        "F1 Score": F1, "AUC": roc_auc
    }
    
    prints = [f"{kpi}: {round(score, 3)}" for kpi,score in results.items()]
    prints = ' | '.join(prints)
    print(prints)
    
    return results
```

Vengono trasformato in tipo categorz le variabili categoriche e il dataset splittato in trani e test

```
### CREATE CATEGORICAL COLUMNS ###

cat_col = [f"feat_{c}" for c in range(10)]
X[cat_col] = X[cat_col].round(2).astype("category")
### TRAIN TEST SPLIT ###

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, shuffle=True, random_state=33)

X_train, X_valid, y_train, y_valid = train_test_split(
    X_train, y_train, test_size=0.2, shuffle=True, random_state=33)

```

**Parameter Touning**

Adesso viene fatto unaclassificayione con LightGBM ,fatta anche una gread search e poi plottati i risultati

```
### DEFINE TUNING VARIABLES ###

param_grid = {
    'n_estimators': 200,
    'learning_rate': [0.3, 0.2, 0.1],
    'num_leaves': [20, 25, 30, 35]
}

def AUC(y_true, y_hat):
    return 'auc', roc_auc_score(y_true, y_hat), True

results = {}

lgbm = LGBMClassifier(random_state=0, n_jobs=-1)
### HYPERPARAM TUNING WITH GRID-SEARCH ###

model = BoostSearch(lgbm, param_grid=param_grid, greater_is_better=True)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric=AUC, early_stopping_rounds=3, verbose=0)
```
```
12 trials detected for ('n_estimators', 'learning_rate', 'num_leaves')

trial: 0001 ### iterations: 00010 ### eval_score: 0.87987
trial: 0002 ### iterations: 00008 ### eval_score: 0.88682
trial: 0003 ### iterations: 00010 ### eval_score: 0.884
trial: 0004 ### iterations: 00007 ### eval_score: 0.87937
trial: 0005 ### iterations: 00025 ### eval_score: 0.90459
trial: 0006 ### iterations: 00016 ### eval_score: 0.8999
trial: 0007 ### iterations: 00018 ### eval_score: 0.89381
trial: 0008 ### iterations: 00021 ### eval_score: 0.90012
trial: 0009 ### iterations: 00009 ### eval_score: 0.89066
trial: 0010 ### iterations: 00014 ### eval_score: 0.89568
trial: 0011 ### iterations: 00013 ### eval_score: 0.88415
trial: 0012 ### iterations: 00010 ### eval_score: 0.88876
BoostSearch(estimator=LGBMClassifier(random_state=0), greater_is_better=True,
            param_grid={'learning_rate': [0.3, 0.2, 0.1], 'n_estimators': 200,
                        'num_leaves': [20, 25, 30, 35]})

```
```
### PLOT AND STORE RESULTS ###
results['Param Tuning'] = binary_performances(y_test, model.predict_proba(X_test))
```

![image](https://user-images.githubusercontent.com/18244055/232047355-ed348cc4-0039-4909-952e-fb1b09971898.png)

 
In questa prima sezione, calcoliamo un adattamento sul nostro set di train cercando solo la migliore combinazione di parametri. Il miglior modello raggiunge una precisione superiore a 0.9 ma con un basso richiamo sui nostri dati di test.


**Parameter Tuning + Feature Selection**

In genere, viene introdotta la selezione delle funzionalità per rimuovere i predittori rumorosi dal set di dati originale. Utilizziamo l'eliminazione delle funzionalità ricorsive (RFE) durante la ricerca del set ottimale di parametri. In altre parole, per ogni configurazione di parametro, ripetiamo RFE sui dati di addestramento iniziale. L'approvvigionamento può essere accelerato configurando parametri di adattamento adeguati, come l'arresto anticipato o impostando passaggi più grandi eliminando le funzionalità peggiori. La pipeline con il punteggio migliore sul set di convalida viene archiviata e pronta per l'uso al momento dell'inferenza.

```
### HYPERPARAM TUNING WITH GRID-SEARCH + RECURSIVE FEATURE ELIMINATION (RFE) ###

model = BoostRFE(lgbm, param_grid=param_grid, min_features_to_select=10, step=3, greater_is_better=True)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric=AUC, early_stopping_rounds=3, verbose=0)
```

```
12 trials detected for ('n_estimators', 'learning_rate', 'num_leaves')

trial: 0001 ### iterations: 00010 ### eval_score: 0.87987
trial: 0002 ### iterations: 00008 ### eval_score: 0.88682
trial: 0003 ### iterations: 00014 ### eval_score: 0.88941
trial: 0004 ### iterations: 00012 ### eval_score: 0.88275
trial: 0005 ### iterations: 00025 ### eval_score: 0.90459
trial: 0006 ### iterations: 00022 ### eval_score: 0.90515
trial: 0007 ### iterations: 00027 ### eval_score: 0.90146
trial: 0008 ### iterations: 00025 ### eval_score: 0.90454
trial: 0009 ### iterations: 00020 ### eval_score: 0.89959
trial: 0010 ### iterations: 00014 ### eval_score: 0.89568
trial: 0011 ### iterations: 00020 ### eval_score: 0.89687
trial: 0012 ### iterations: 00015 ### eval_score: 0.89909
BoostRFE(estimator=LGBMClassifier(random_state=0), greater_is_better=True,
         min_features_to_select=10,
         param_grid={'learning_rate': [0.3, 0.2, 0.1], 'n_estimators': 200,
                     'num_leaves': [20, 25, 30, 35]},
         step=3)
```

```
### PLOT AND STORE RESULTS ###
results['Param Tuning + RFE'] = binary_performances(y_test, model.predict_proba(X_test))
```

![image](https://user-images.githubusercontent.com/18244055/232047842-5c00b638-4047-45fe-bb57-a94ea6ec4823.png)

 
In questa situazione, registriamo un miglioramento generale ma mantenendo bassi valori di Recall e F1 Score.

**Parameter Tuning + Feature Selection with SHAP**

Alla fine riproponiamo la stessa procedura di prima ma utilizzando SHAP per RFE. SHAP è estremamente efficiente se utilizzato in combinazione con modelli basati su albero. Utilizza un approccio ad albero per seguire gli alberi ed estrarre il numero di esempi di addestramento che scendono in ogni foglia per fornire i calcoli in background. È anche meno incline ad essere troppo sicuro perché possiamo calcolare l'importanza sul set di validazione e non sui dati di addestramento (come le classiche importanza basate su albero).

```
### HYPERPARAM TUNING WITH GRID-SEARCH + RECURSIVE FEATURE ELIMINATION (RFE) WITH SHAP ###

model = BoostRFE(lgbm, param_grid=param_grid, min_features_to_select=10, step=3, greater_is_better=True,
                 importance_type='shap_importances', train_importance=False)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric=AUC, early_stopping_rounds=3, verbose=0)
```

```
12 trials detected for ('n_estimators', 'learning_rate', 'num_leaves')

trial: 0001 ### iterations: 00046 ### eval_score: 0.91769
trial: 0002 ### iterations: 00026 ### eval_score: 0.91573
trial: 0003 ### iterations: 00061 ### eval_score: 0.93528
trial: 0004 ### iterations: 00035 ### eval_score: 0.91223
trial: 0005 ### iterations: 00062 ### eval_score: 0.91467
trial: 0006 ### iterations: 00030 ### eval_score: 0.90345
trial: 0007 ### iterations: 00085 ### eval_score: 0.91516
trial: 0008 ### iterations: 00024 ### eval_score: 0.90362
trial: 0009 ### iterations: 00064 ### eval_score: 0.91703
trial: 0010 ### iterations: 00090 ### eval_score: 0.94616
trial: 0011 ### iterations: 00051 ### eval_score: 0.90968
trial: 0012 ### iterations: 00010 ### eval_score: 0.89363
BoostRFE(estimator=LGBMClassifier(random_state=0), greater_is_better=True,
         importance_type='shap_importances', min_features_to_select=10,
         param_grid={'learning_rate': [0.3, 0.2, 0.1], 'n_estimators': 200,
                     'num_leaves': [20, 25, 30, 35]},
         step=3, train_importance=False)
```

```
### PLOT AND STORE RESULTS ###
results['Param Tuning + RFE w/ SHAP'] = binary_performances(y_test, model.predict_proba(X_test))
```

![image](https://user-images.githubusercontent.com/18244055/232048612-2df7e80f-0b34-4f67-bb16-f76128dec031.png)

 
Registriamo un grande miglioramento nel Recall e nell’F1-score. SHAP è in grado di scaricare le caratteristiche categoriali di bassa qualità preservando solo i migliori predittori.
Plottiamo i risultati dei metodi visti


```
plt.figure(figsize=(12,5))
plt.bar(np.arange(4)-0.05, results['Param Tuning'].values(), 
        alpha=0.5, width=0.1, label='Param Tuning')
plt.bar(np.arange(4)+0.05, results['Param Tuning + RFE'].values(), 
        alpha=0.5, width=0.1, label='Param Tuning + RFE')
plt.bar(np.arange(4)+0.15, results['Param Tuning + RFE w/ SHAP'].values(), 
        alpha=0.5, width=0.1, label='Param Tuning + RFE w/ SHAP')

plt.xticks(range(4), results['Param Tuning'].keys())
plt.ylabel('scores'); plt.legend()
plt.show()

``` 

![image](https://user-images.githubusercontent.com/18244055/232048729-e1bfed00-bc92-4e98-aa96-e5f5f4695a55.png)




**Cross Validation in Sklearn K-Fold Stratified K-Fold **
Nel tutorial di oggi, vedremo varie tecniche di convalida incrociata in Sklearn come la convalida incrociata K-fold, la convalida incrociata Stratified K-fold cross-validation.Esamineremo come queste tecniche di convalida incrociata aiutano a valutare meglio i modelli di apprendimento automatico insieme a esempi.

 
![image](https://user-images.githubusercontent.com/18244055/232048798-3e4b2f3d-1c83-4947-9dca-331071a2a838.png)


Approccio Comune
Nell'approccio hold-out, il set di dati è suddiviso in train e set di test con campionamento casuale. Il set di train viene utilizzato per addestrare il modello e il set di test viene utilizzato per verificarne l'accuratezza con dati invisibili. Se la precisione sono quasi gli stessi tra train e test, si dice che il modello si sia generalizzato bene. È comune utilizzare l'80% dei dati per la formazione e il restante 20% per i test.

Vantaggi
* È semplice e facile da implementare
* Il tempo di esecuzione è inferiore.
Svantaggi
* Se il set di dati stesso è piccolo, mettere da parte porzioni per il test ridurrebbe la robustezza del modello. Questo perché il campione di addestramento potrebbe non essere rappresentativo dell'intero set di dati.
* Le metriche di valutazione possono variare a causa della casualità della divisione tra il train e il set di prova.
* Sebbene la divisione 80-20 per il test e  il train sia ampiamente seguita, non esiste una regola empirica per la divisione e quindi i risultati possono variare in base a come viene eseguita la divisione del test e del train.
K-fold e StratifiedFold lavora allo stesso modo unica differenza che  StratifiedKFold mantiene la proporzione tra 0 e 1 che hai sul dataset originale


**K-Fold Cross-Validation**

Nell'approccio K-Fold Cross-Validation, il set di dati è suddiviso in K-fold. Ora nella prima iterazione, la prima fold è riservata al test e il modello viene addestrato sui dati delle restanti fold.
Nell'iterazione successiva, la seconda fold è riservata al test e le restanti fold sono utilizzate per l'addestramento. Questo è continuato fino alla K-esima iterazione. L'accuratezza ottenuta in ogni iterazione viene utilizzata per derivare l'accuratezza media complessiva per il modello.

Vantaggi
* La convalida incrociata K-Fold è utile quando il set di dati è piccolo e suddividendolo non è possibile suddividerlo in un set di test del train  (approccio hold out) senza perdere dati utili per l'allenamento.
* Aiuta a creare un modello robusto con bassa varianza e bassa distorsione poiché viene addestrato su tutti i dati
Svantaggi
* Il principale svantaggio della convalida incrociata K-Fold è che la formazione deve essere eseguita K-volte e quindi consuma più tempo e risorse,
* Non consigliato per l'uso con dati di serie temporali sequenziali.
* Quando il set di dati è sbilanciato, la convalida incrociata K-fold potrebbe non dare buoni risultati. Questo perché alcune fold potrebbero avere solo pochi o nessun record per la classe di minoranza.

**Stratified K-Fold Cross-Validation**
Stratified K-Fold Cross-Validation è utile quando i dati sono sbilanciati. Durante il campionamento dei dati in K-fold, si assicura che la distribuzione di tutte le classi in ogni fold sia mantenuta. Ad esempio, se nel set di dati il 98% dei dati appartiene alla classe B e il 2% alla classe A, il campionamento stratificato assicurerà che ogni fold contenga le due classi nello stesso rapporto dal 98% al 2%.
Vantaggio
* La convalida incrociata K-fold stratificata è consigliata quando il set di dati è sbilanciato.

StratifiedKFold porta la convalida incrociata un ulteriore passo avanti. La distribuzione delle classi nel set di dati viene conservata nelle suddivisioni di addestramento e test. Pertanto, nelle attività di classificazione con distribuzioni di classi sbilanciate, dovremmo preferire StratifiedKFold su K-Fold.


**KFold  in Palantir **

Ho usato KFold per selezionare le migliori variabili

```
from foundry_ml import Model, Stage
def kfold(complete_2019_distinct_df):
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    from sklearn.feature_selection import SelectFromModel
    df = get_schema2(complete_2019_distinct_df).drop('modello_di_riferimento','customer_key','dt_riferimento','privacy_profilazione')
    df = df.toPandas()
    schema = get_schema(df)
    df = df.astype(schema, copy=False)
    y = df['label']
    df = df.drop('label',axis=1)
    print(df.info())
    def kfold(X, y, n_splits=5, random_state=23, clf='lgb'):
        from sklearn.model_selection import StratifiedKFold,KFold
        #mi creo un dataframes pandas vuoto in cui dopo mettere le variabili e le metriche ad ogni iterazione
        feature_importance = pd.DataFrame(columns=['feature', 'importance', 'fold','validation_metric','train_metric'])
        folds =  KFold(n_splits=n_splits)
        for n_fold, (trn_idx, val_idx) in enumerate(folds.split(X)):#con enumerate ho anche 1,2,3 il numero di iterazione che metto come numero di fold
            X_train, y_train = X.iloc[trn_idx], y.iloc[trn_idx]
            X_test, y_test = X.iloc[val_idx], y.iloc[val_idx]

            if clf == 'lgb':
                params = {
                    'boosting_type': 'gbdt',
                    'objective': 'binary',
                    'num_leaves': 31,
                    'learning_rate': 0.05,
                    'n_estimators' :10000,
                    'feature_fraction': 0.9,
                    'bagging_fraction': 0.8,
                    'bagging_freq': 5,
                    'verbose': 0,
                    'max_cat_to_onehot': 4,
                    'lambda_l1': 1,
                    'lambda_l2': 1,
                    'seed': 100
                }

                gbm = LGBMClassifier(**params)
                gbm.fit(X_train, y_train,eval_set=[(X_train, y_train), (X_test, y_test)],
                        eval_metric='auc', verbose=30, early_stopping_rounds=100)

                print('best iteration: {}'.format(gbm.best_iteration_))
                print('best score: {}'.format(gbm.best_score_))

                valid_score = gbm.best_score_['valid_1']['auc']
                train_score = gbm.best_score_['training']['auc']

                feature_importance = feature_importance.append(pd.DataFrame({
                    'importance': gbm.feature_importances_,
                    'fold': [n_fold + 1] * X.shape[1],
                    'feature': X.columns.tolist(),
                    'validation_metric':valid_score,
                    'train_metric':train_score}))
            
        return feature_importance
    feature_importance= kfold(df, y,n_splits=5, random_state=23, clf='lgb')
    return spark.createDataFrame(feature_importance)
```

Ho messo n_splits=5 quindi dividerà i dati in 5 Fold.
Nel log ti trovi le performance per ciascuna fold
 
![image](https://user-images.githubusercontent.com/18244055/232049198-d479cf6d-3e5d-404b-8157-d6898500e607.png)

In output mi sono fatto restituire le variabili più importanti e le performance di ogni Fold.
Nel dataset df ho 864 colonne nel dataset che mi viene restituito avro 864*5Fold = 4.320. Se faccio il contour

![image](https://user-images.githubusercontent.com/18244055/232049244-57074362-7fce-4d9f-befa-ee45722b34c7.png)
 
Come vedi hai 864 per ogni fold riche ogni riga contiene una variabile con imprtance.
Adesso seleziono la migliore fold con validation_metric più alta

```
def unnamed_6(kfold):
    migliore_performance =kfold.agg(F.max('validation_metric')).collect()[0][0]
    migliore = kfold.filter(F.col("validation_metric") == migliore_performance)
    return migliore
```

è la 3 fold, e come vedi hai le variabili è l’importanza.Ci sono variabili con importanza zero 
 
![image](https://user-images.githubusercontent.com/18244055/232049363-d1545347-a39c-48f3-a7f0-941880709bee.png)

Le variabili più importanti sono
 
![image](https://user-images.githubusercontent.com/18244055/232049388-d3675082-b09b-4d6e-b0a7-ad5e2185b45d.png)

Seleziono una lista delle variabili che non hanno zero importanza
migliori_features = migliore.filter(F.col("importance")>0).rdd.map(lambda row : row[0]).collect()

Adesso mi creo un dataframes spark contenente  ![image](https://user-images.githubusercontent.com/18244055/232049444-d968614f-e958-4f3f-813f-5202f63bda2d.png) le variabili che poi posso usare in un modello

```
    my_dict = {
    'feature': migliori_features
    }
    return spark.createDataFrame(pd.DataFrame(my_dict))
```
il nuovo dataframes contiene  la metà delle variabili,puoi pensare di tagliare ancora e prendere le top 100 variabili vedi tu .

**Stratified K-Fold**

Come detto fa le stesse cose di k-fold tranne che mantenere nelle varie fold la proporzione della variabile target.E’ migliore per dati sbilanciati
```
def selectKbest2(complete_2019_distinct_df):
    import lightgbm as lgb
    from sklearn.metrics import accuracy_score

    df = get_schema2(complete_2019_distinct_df).drop('modello_di_riferimento','customer_key','dt_riferimento','privacy_profilazione')
    
    df = df.toPandas()
    schema = get_schema(df)
    df = df.astype(schema, copy=False)
    y = df['label']
    df = df.drop('label',axis=1)
    print(df.info())
    
    def Stratifieldk(X, y , n_splits=5, random_state=23, clf='lgb'):
        from sklearn.model_selection import StratifiedKFold
        feature_importance = pd.DataFrame(columns=['feature', 'importance', 'fold','validation_metric','train_metric'])
        folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

        for n_fold, (trn_idx, val_idx) in enumerate(folds.split(X, y)):
            X_train, y_train = X.iloc[trn_idx], y.iloc[trn_idx]
            X_test, y_test = X.iloc[val_idx], y.iloc[val_idx]

            if clf == 'lgb':

                params = {
                    'boosting_type': 'gbdt',
                    'objective': 'binary',
                    'num_leaves': 31,
                    'learning_rate': 0.05,
                    'n_estimators' :10000,
                    'feature_fraction': 0.9,
                    'bagging_fraction': 0.8,
                    'bagging_freq': 5,
                    'verbose': 0,
                    'max_cat_to_onehot': 4,
                    'lambda_l1': 1,
                    'lambda_l2': 1,
                    'seed': 100
                }

                gbm = LGBMClassifier(**params)
                gbm.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_test, y_test)],
                        eval_metric='auc', verbose=30, early_stopping_rounds=100)
                print('best iteration: {}'.format(gbm.best_iteration_))
                print('best socore {}'.format(gbm.best_score_))
                valid_score = gbm.best_score_['valid_1']['auc']
                train_score = gbm.best_score_['training']['auc']
                feature_importance = feature_importance.append(pd.DataFrame({
                    'importance': gbm.feature_importances_,
                    'fold': [n_fold + 1] * X.shape[1],
                    'feature': X.columns.tolist(),
                    'validation_metric':valid_score,
                    'train_metric':train_score}))
           return feature_importance

    feature_importance= Stratifieldk(df, y, n_splits=5, random_state=23, clf='lgb')
    return spark.createDataFrame(feature_importance)
```

Ho messo n_splits=5 quindi dividerà i dati in 5 Fold.
Nel log ti trovi le performance per ciascuna fold

![image](https://user-images.githubusercontent.com/18244055/232049751-604b9780-0bc9-43c6-8330-63012caae020.png)

In output mi sono fatto restituire le variabili più importanti e le performance di ogni Fold.
Nel dataset df ho 864 colonne nel dataset che mi viene restituito avro 864*5Fold = 4.320. Se faccio il contour

![image](https://user-images.githubusercontent.com/18244055/232049801-8b2cab46-3717-4408-b217-ea80bf1c30b2.png)
 
Come vedi hai 864 per ogni fold riche ogni riga contiene una variabile con imprtance.

Adesso seleziono la migliore fold con validation_metric più alta

```
def unnamed_7(selectKbest2):

    migliore_performance =selectKbest2.agg(F.max('validation_metric')).collect()[0][0]
    migliore = selectKbest2.filter(F.col("validation_metric") == migliore_performance)
    return migliore
```

è la 5 fold, e come vedi hai le variabili è l’importanza.Ci sono variabili con importanza zero 

![image](https://user-images.githubusercontent.com/18244055/232049942-2d0646d9-04ca-493c-a603-ed7cdfd97b2f.png)

Le variabili più importanti sono

![image](https://user-images.githubusercontent.com/18244055/232049971-5855c2ae-d003-4619-9c20-ab0898317793.png)

 
Seleziono una lista delle variabili che non hanno zero importanza
```
migliori_features = migliore.filter(F.col("importance")>0).rdd.map(lambda row : row[0]).collect()
```

Adesso mi creo un dataframes spark contenente le variabili che poi posso usare in un modello

```    
my_dict = {
    'feature': migliori_features
    }
return spark.createDataFrame(pd.DataFrame(my_dict))
```
il nuovo dataframes contiene  la metà delle variabili,puoi pensare di tagliare ancora e prendere le top 100 variabili vedi tu .

**Diversi metodi messi insieme (Correlazione di Pearson,Chi-squared,Recursive Feature elimination,Lasso,SelectFromModel)**

https://towardsdatascience.com/the-5-feature-selection-algorithms-every-data-scientist-need-to-know-3a6b566efd2
Vedremo una serie di metodi che poi mettiamo insieme per avere una valutazione delle variabili su tutti i metodi:
La prima cosa che faccio è mettere i missing a 0 (ma seleziona altri metodi se vuoi per l’imputazione dei missing) importante per questi metodi devono essere imputati.

```
df = get_schema2(complete_2019_distinct_df).drop('modello_di_riferimento','customer_key','dt_riferimento','privacy_profilazione').fillna(0)
variabili_categoriche =[nome for nome, tipo in complete_2019_distinct_df.dtypes if tipo =='string']
df = df.drop(*variabili_categoriche)
```

Inoltre come vedi ho eliminato le variabili categoriche.
Adesso tolgo la variabile target e la metto in y

```
df = df.toPandas()
schema = get_schema(df)
df = df.astype(schema, copy=False)
y = df['label']
X = df.drop('label', axis=1)
num_feats = len(X.columns)
```

Importante alcuni metodi richiedono lo scaler delle variabili :

```
from sklearn.preprocessing import MinMaxScaler
X_norm = MinMaxScaler().fit_transform(X)
feature_name = X.columns.tolist()
```

Adesso inseriamo i vari metodi
* Maledizione della dimensionalità — Overfitting

![image](https://user-images.githubusercontent.com/18244055/232050827-487c95a1-27e8-4f97-ae1e-23962b763245.png)

Se abbiamo più colonne nei dati rispetto al numero di righe, saremo in grado di adattare perfettamente i nostri dati di addestramento, ma ciò non si generalizzerà ai nuovi campioni. E così non impariamo assolutamente nulla.

* **Pearson Correlation**
![image](https://user-images.githubusercontent.com/18244055/232050905-72fec207-1ae1-4cff-bf9d-1bdb6ad7b7e2.png)

 
Questo è un metodo basato su filtri.
Verifichiamo il valore assoluto della correlazione di Pearson tra il target e le caratteristiche numeriche nel nostro set di dati. Manteniamo le prime n caratteristiche in base a questo criterio.

```
##########################################
#       Correlazione                     #
##########################################
def cor_selector(X, y,num_feats):
    cor_list = []
    feature_name = X.columns.tolist()
    # calculate the correlation with y for each feature
    for i in X.columns.tolist():
        cor = np.corrcoef(X[i], y)[0, 1]
        cor_list.append(cor)
    # replace NaN with 0
    cor_list = [0 if np.isnan(i) else i for i in cor_list]
    # feature name
    cor_feature = X.iloc[:,np.argsort(np.abs(cor_list))[-num_feats:]].columns.tolist()
    # feature selection? 0 for not select, 1 for select
    cor_support = [True if i in cor_feature else False for i in feature_name]
    return cor_support, cor_feature
cor_support, cor_feature = cor_selector(X, y,num_feats)

```

* **Chi-Squared**
Questo è un altro metodo basato su filtri.
In questo metodo, calcoliamo la metrica del chi quadrato tra l'obiettivo e la variabile numerica e selezioniamo solo la variabile con i valori massimi di chi quadrato.

![image](https://user-images.githubusercontent.com/18244055/232051092-9110d652-eb38-426c-bcbd-6e2eb4820637.png)

```
##########################################
#     Chi-quadro                         #
##########################################

from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import chi2

chi_selector = SelectKBest(chi2, k=num_feats)
chi_selector.fit(X_norm, y)
chi_support = chi_selector.get_support()
chi_feature = X.loc[:,chi_support].columns.tolist()
```

* **Recursive Feature Elimination**
Questo è un metodo basato su wrapper. Come ho detto prima, i metodi wrapper considerano la selezione di un insieme di funzionalità come un problema di ricerca.
Dalla documentazione di sklearn:
L'obiettivo dell'eliminazione delle funzionalità ricorsive (RFE) è selezionare le funzionalità considerando in modo ricorsivo insiemi di funzionalità sempre più piccoli. In primo luogo, lo stimatore viene addestrato sull'insieme iniziale di caratteristiche e l'importanza di ciascuna caratteristica viene ottenuta tramite un attributo coef_ o tramite un attributo feature_importances_. Quindi, le funzionalità meno importanti vengono eliminate dal set di funzionalità corrente. Tale procedura viene ripetuta in modo ricorsivo sul gruppo potato fino al raggiungimento del numero di caratteristiche desiderate da selezionare.
Come avrai intuito, potremmo utilizzare qualsiasi stimatore con il metodo. In questo caso, utilizziamo LogisticRegression e RFE osserva l'attributo coef_ dell'oggetto LogisticRegression.

```
###########################################
#     Recursive feature selection         #
###########################################
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
rfe_selector = RFE(estimator=LogisticRegression(), n_features_to_select=num_feats, step=10, verbose=5)
rfe_selector.fit(X_norm, y)
rfe_support = rfe_selector.get_support()
rfe_feature = X.loc[:,rfe_support].columns.tolist()
```


* **Lasso: SelectFromModel**
![image](https://user-images.githubusercontent.com/18244055/232051362-6fb05c7e-534c-41f8-b8dd-f26b4cd86969.png)

Questo è un metodo incorporato. Come detto in precedenza, i metodi incorporati utilizzano algoritmi che dispongono di metodi di selezione delle funzionalità incorporati.
Ad esempio, Lazo e RF hanno i propri metodi di selezione delle funzioni. Regolarizzatore lazo costringe molti pesi delle funzionalità a essere zero.
Qui usiamo Lasso per selezionare le variabili.

```
###########################################
#     Lasso                               #
###########################################

from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression

embeded_lr_selector = SelectFromModel(LogisticRegression(penalty="l1", solver='liblinear'), max_features=num_feats)
embeded_lr_selector.fit(X_norm, y)
embeded_lr_support = embeded_lr_selector.get_support()
embeded_lr_feature = X.loc[:,embeded_lr_support].columns.tolist()
```

* **Tree-based: SelectFromModel**
Potremmo usare un LightGBM. O un oggetto XGBoost purché abbia un attributo feature_importances_.

```
###########################################
#   Tree-based: SelectFromModel           #
###########################################
from sklearn.feature_selection import SelectFromModel
from lightgbm import LGBMClassifier

lgbc=LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=32, colsample_bytree=0.2,
            reg_alpha=3, reg_lambda=1, min_split_gain=0.01, min_child_weight=40)

embeded_lgb_selector = SelectFromModel(lgbc, max_features=num_feats)
embeded_lgb_selector.fit(X, y)
embeded_lgb_support = embeded_lgb_selector.get_support()
embeded_lgb_feature = X.loc[:,embeded_lgb_support].columns.tolist()
```

Adesso mettiamo insieme tutti I metodi visti

```
###########################################
#   Metto tutti i metodi insieme          #
###########################################
# put all selection together
feature_selection_df = pd.DataFrame({'Feature':feature_name,
                                        'Pearson':cor_support,
                                        'Chi-2':chi_support,
                                        'RFE':rfe_support,
                                        'Logistics':embeded_lr_support,
                                        'LightGBM':embeded_lgb_support})
# count the selected times for each feature
feature_selection_df['Total'] = np.sum(feature_selection_df, axis=1)
# display the top 100
feature_selection_df = feature_selection_df.sort_values(['Total','Feature'] , ascending=False)
#feature_selection_df.index = range(1, len(feature_selection_df)+1)

return spark.createDataFrame(feature_selection_df)
```
![image](https://user-images.githubusercontent.com/18244055/232051557-340f4f46-8fd8-4db2-b194-05471544a951.png)
![image](https://user-images.githubusercontent.com/18244055/232051584-abb51f24-8ff9-4919-93a3-0ba1460c8744.png)
 
 
Come vedi ci sono variabili che sono bune per tutti e 5 i metodi altre per solo 3 o per 4.


**Teniche selezione Features**

Vedremo una serie di tecniche per la selezione delle variabili.
Il github è qui: https://github.com/mgmarques/Kaggle/blob/master/Titanic/Titanic.ipynb
Importante: 3.5  Combine Features Selection Methods vengono combinati diversi metodi per selezionare le varibili più importanti
 3  Select Features
	3.1  First check for any correlations between features
	3.1.1  Drop the features with highest correlations to other Features:
	3.1.2  Identify and treat multicollinearity:
	3.2  Feature Selection by Filter Methods
	3.2.1  Feature Selection by Model based ranking
	3.2.2  Feature Selection by SelectKBest:
	3.3  Wrapper Methods
	3.3.1  Backward Elimination
	3.3.1.1  Backward Elimination By P-values
	3.3.1.2  Backward Elimination By Accuracy – A Sequential Backward Selection
	3.3.2  Select Features by Recursive Feature Elimination
	3.4  Select Features by Embedded Methods
	3.4.1  Feature Selection by Mean Decrease Impurity
	3.4.2  Feature Selection by Mean Decrease Accuracy
	3.4.3  Feature Selection by Permutation with Shadow Features
	3.4.4  Feature Selection by Gradient Boosting
	3.4.5  Feature Selection by Regularized Models
	3.5  Combine Features Selection Methods
	3.6  Chose The Features From The Selection Methods

Tutte le funzionalità che troviamo nel set di dati potrebbero non essere utili nella creazione di un modello di apprendimento automatico per effettuare la previsione necessaria. L'utilizzo di alcune delle funzionalità potrebbe persino peggiorare le previsioni.
 
![image](https://user-images.githubusercontent.com/18244055/232051860-adbc66d2-3cc0-4d49-953b-fcd93d22d156.png)


Spesso nella scienza dei dati abbiamo centinaia o addirittura milioni di funzionalità e vogliamo un modo per creare un modello che includa solo le funzionalità più importanti. Questo ha tre vantaggi.
* Riduce la varianza del modello, e quindi l'overfitting.
* Riduce la complessità di un modello e ne facilita l'interpretazione.
* Migliora la precisione di un modello se viene scelto il sottoinsieme corretto.
* Infine, riduce il costo (e il tempo) computazionale dell'addestramento di un modello.

Quindi, un modo alternativo per ridurre la complessità del modello ed evitare l'overfitting è la riduzione della dimensionalità tramite la selezione delle caratteristiche, che è particolarmente utile per i modelli non regolari. Esistono due categorie principali di tecniche di riduzione della dimensionalità: selezione delle caratteristiche ed estrazione delle caratteristiche. Usando la selezione di features, selezioniamo un sottoinsieme delle features originali. Nell'estrazione di features, deriviamo informazioni dal set di funzionalità per costruire un nuovo sottospazio di funzionalità.
Esistono varie metodologie e tecniche che puoi utilizzare per sotto impostare lo spazio delle funzionalità e aiutare i tuoi modelli a funzionare in modo migliore ed efficiente. Quindi iniziamo.
Per prima cosa controlla eventuali correlazioni tra le caratteristiche
La correlazione è un termine statistico che nell'uso comune si riferisce a quanto siano vicine due caratteristiche all'avere una relazione lineare tra loro. La correlazione di Pearson che misura la correlazione lineare tra due caratteristiche, il valore risultante si trova in [-1;1], con -1 che significa perfetta correlazione negativa (quando una caratteristica aumenta, l'altra diminuisce), +1 significa perfetta correlazione positiva e 0 significa nessuna correlazione lineare tra le due caratteristiche.
**Le caratteristiche con alta correlazione sono più linearmente dipendenti e quindi hanno quasi lo stesso effetto sulla variabile dipendente. Quindi, quando due funzionalità hanno una correlazione elevata, possiamo eliminare una delle due funzionalità.**
Ci sono cinque ipotesi che vengono fatte rispetto alla correlazione di Pearson:
* La funzione deve essere misurazioni di intervallo o di rapporto.
* Le variabili devono essere distribuite approssimativamente normalmente.
* Esiste una relazione lineare tra le due variabili.
* I valori anomali vengono ridotti al minimo o rimossi del tutto
* C'è omoscedasticità dei dati. L'omoscedasticità significa fondamentalmente che le varianze lungo la linea del miglior adattamento rimangono simili mentre ci si sposta lungo la linea.

Un ovvio svantaggio della correlazione di Pearson come meccanismo di classificazione delle caratteristiche è che è sensibile solo a una relazione lineare. Se la relazione non è lineare, la correlazione di Pearson può essere prossima allo zero anche se c'è una corrispondenza 1-1 tra le due variabili. Ad esempio, la correlazione tra x e x2 è zero, quando x è centrato su 0.
Inoltre, basarsi solo sul valore di correlazione nell'interpretazione della relazione di due variabili può essere altamente fuorviante, quindi vale sempre la pena tracciare i dati come abbiamo fatto nella fase EDA.
Le seguenti linee guida che interpretano il coefficiente di correlazione di Pearson (r):
 
![image](https://user-images.githubusercontent.com/18244055/232052115-7abf5e1c-f3ee-4583-9c65-e8e54286e1be.png)


La matrice di correlazione è identica a una matrice di covarianza calcolata da dati standardizzati. La matrice di correlazione è una matrice quadrata che contiene i coefficienti di correlazione momento-prodotto di Pearson (spesso abbreviati come r di Pearson), che misurano la dipendenza lineare tra coppie di caratteristiche. Il coefficiente di correlazione di Pearson può essere semplicemente calcolato come la covarianza tra due caratteristiche xey (numeratore) divisa per il prodotto delle loro deviazioni standard (denominatore):
La covarianza tra le caratteristiche standardizzate è infatti uguale al loro coefficiente di correlazione lineare.
Verifichiamo quali sono le correlazioni più alte con i sopravvissuti, ora creerò una matrice di correlazione per quantificare la relazione lineare tra le caratteristiche. Per fare ciò, utilizzo la funzione corrcoef di NumPy e la funzione heatmap di seaborn per tracciare l'array di matrice di correlazione come mappa termica.

```
corr = data.loc[:, 'Survived':].corr()
    top_corr_cols = corr[abs(corr.Survived)>=0.06].Survived.sort_values(ascending=False).keys()
    top_corr = corr.loc[top_corr_cols, top_corr_cols]
    dropSelf = np.zeros_like(top_corr)
    dropSelf[np.triu_indices_from(dropSelf)] = True
    plt.figure(figsize=(15, 15))
    sns.heatmap(top_corr, cmap=sns.diverging_palette(220, 10, as_cmap=True), annot=True, fmt=".2f", mask=dropSelf)
    sns.set(font_scale=0.8)
    plt.show()
```

![image](https://user-images.githubusercontent.com/18244055/232052199-38f5ad8a-c707-45e3-bb81-f484a13ca7ea.png)

 
Vediamo che abbiamo più surname tra 0,05 e 0,06 di correlazione con Survived.
Ecco l’elenco

```
display(corr[(abs(corr.Survived)>=0.05) & (abs(corr.Survived)<0.06)].Survived.sort_values(ascending=False).keys())
    del corr, dropSelf, top_corr
```

```
Index(['surname_Harper', 'surname_Beckwith', 'surname_Goldenberg',
           'surname_Moor', 'surname_Chambers', 'surname_Hamalainen',
           'surname_Dick', 'surname_Taylor', 'surname_Doling', 'surname_Gordon',
           'surname_Beane', 'surname_Hippach', 'surname_Bishop',
           'surname_Mellinger', 'surname_Yarred', 'Personal_Titles_Royalty'],
          dtype='object')
```

**Elimina le features con le correlazioni più elevate ad altre funzionalità:**
La collinearità è lo stato in cui due variabili sono altamente correlate e contengono informazioni simili sulla varianza all'interno di un determinato set di dati. E come vedi sopra, è facile trovare le collinearità più alte (Titoli_personali_Mrs, Titoli_personali_Mr e Fare.
Dovresti sempre preoccuparti della collinearità, indipendentemente dal fatto che il modello/metodo sia lineare o meno, o che l'attività principale sia la previsione o la classificazione.
Assumere un numero di covariate/caratteristiche linearmente correlate presenti nel set di dati e Random Forest come metodo. Ovviamente, la selezione casuale per nodo può selezionare solo (o principalmente) caratteristiche collineari che possono/si tradurranno in una scarsa divisione, e ciò può accadere ripetutamente, influenzando così negativamente le prestazioni.
Ora, le caratteristiche collineari possono essere meno informative del risultato rispetto alle altre caratteristiche (non collineari) e come tali dovrebbero comunque essere considerate per l'eliminazione dal set di caratteristiche. Tuttavia, supponiamo che le funzionalità siano classificate in alto nell'elenco di "importanza delle funzionalità" prodotto da RF. In quanto tali verrebbero mantenuti nel set di dati aumentando inutilmente la dimensionalità. Quindi, in pratica, controllerei sempre, come passaggio esplorativo (tra molti correlati), l'associazione a coppie delle caratteristiche, inclusa la correlazione lineare.

**Identificare e trattare la multicollinearità:**
La multicollinearità è più problematica da rilevare perché emerge quando tre o più variabili, che sono altamente correlate, sono incluse all'interno di un modello, portando a stime inaffidabili e instabili dei coefficienti di regressione. A peggiorare le cose, la multicollinearità può emergere anche quando coppie isolate di variabili non sono collineari.

Per identificare, dobbiamo iniziare con il coefficiente di determinazione, r2, è il quadrato del coefficiente di correlazione di Pearson r. Il coefficiente di determinazione, rispetto alla correlazione, è la proporzione della varianza condivisa da entrambe le variabili. Fornisce una misura della quantità di variazione che può essere spiegata dal modello (la correlazione è il modello). A volte viene espresso come percentuale (ad es. 36% invece di 0,36) quando discutiamo della proporzione di varianza spiegata dalla correlazione. Tuttavia, non dovresti scrivere r2 = 36% o qualsiasi altra percentuale. Dovresti scriverlo come proporzione (ad esempio, r2 = 0,36).
Già il **Variance Inflation Factor (VIF)** è una misura della collinearità tra le variabili predittive all'interno di una regressione multipla. Può essere calcolato per ciascun predittore eseguendo una regressione lineare di quel predittore su tutti gli altri predittori e quindi ottenendo l'R2 da tale regressione. Viene calcolato prendendo il rapporto tra la varianza di tutti i beta di un dato modello diviso per la varianza di una singola beta se fosse adatta da sola [1/(1-R2)]. Pertanto, un VIF di 1,8 ci dice che la varianza (il quadrato dell'errore standard) di un particolare coefficiente è dell'80% maggiore di quanto sarebbe se quel predittore fosse completamente non correlato con tutti gli altri predittori. Il VIF ha un limite inferiore di 1 ma nessun limite superiore. Le autorità differiscono su quanto deve essere alto il VIF per costituire un problema (es: 2,50 (R2 uguale a 0,6), a volte 5 (R2 uguale a .8), o maggiore di 10 (R2 uguale a 0,9) e così via).
Ma ci sono diverse situazioni in cui la multicollinearità può essere tranquillamente ignorata:
* I termini di interazione e i termini di ordine superiore (ad esempio, predittori quadrati e cubi) sono correlati ai termini degli effetti principali perché includono i termini degli effetti principali. Ops! A volte usiamo i polinomi per risolvere i problemi, anzi! Ma mantieni la calma, in questi casi, standardizzare i predittori può rimuovere la multicollinearità.
* Indicatore, come dummy o one-hot-encode, che rappresenta una variabile categoriale con tre o più categorie. Se la proporzione di casi nella categoria di riferimento è piccola, l'indicatore avrà necessariamente VIF elevati, anche se la categoria non è associata ad altre variabili nel modello di regressione. Tuttavia, è necessario verificare se alcuni manichini sono collineari o hanno multicollinearità con altre funzionalità al di fuori dei loro manichini.
* Funzione di controllo se la funzione di interesse non ha VIF elevati. Ecco il problema della multicollinearità: è solo un problema per le caratteristiche collineari. Aumenta gli errori standard dei loro coefficienti e può rendere tali coefficienti instabili in diversi modi. Ma fintanto che la funzione collineare viene utilizzata solo come funzione di controllo e non sono collineari con la funzione di interesse, non ci sono problemi. I coefficienti degli elementi di interesse non sono influenzati e l'andamento dell'elemento di controllo come controllo non è pregiudicato.
Quindi, in generale, potremmo eseguire lo stesso modello due volte, una volta con multicollinearità grave e una volta con multicollinearità moderata. Ciò fornisce un ottimo confronto testa a testa e rivela i classici effetti della multicollinearità. Tuttavia, quando la standardizzazione dei predittori non funziona, puoi provare altre soluzioni come:

* rimuovendo predittori altamente correlati
* combinando linearmente i predittori, ad esempio sommandoli insieme
* eseguire analisi completamente diverse, come la regressione parziale dei minimi quadrati o l'analisi delle componenti principali

Quando consideri una soluzione, tieni presente che tutti i rimedi hanno potenziali svantaggi. Se riesci a convivere con stime dei coefficienti meno precise o un modello che ha un R quadrato elevato ma pochi predittori significativi, non fare nulla può essere la decisione corretta perché non influirà sull'adattamento.
Dato il potenziale di correlazione tra i predittori, avremo la visualizzazione dei fattori di inflazione della varianza (VIF), che indicano la misura in cui la multicollinearità è presente in un'analisi di regressione. Quindi tali variabili devono essere rimosse dal modello. Eliminare una variabile alla volta e quindi controllare di nuovo la VIF per il modello è il modo migliore per farlo.
Quindi, inizio l'analisi rimosse le 3 caratteristiche con le collinearità più alte e i cognomi diversi dal mio cognome di controllo_Solo e correlazione con sopravvissuto inferiore a 0,05, ed eseguo VIF.

```
#Step 1: Remove the higest correlations and run a multiple regression
    cols = [ 'family',
             'non_relatives',
             'surname_Alone',
             'surname_Baclini',
             'surname_Carter',
             'surname_Richards',
             'surname_Harper', 'surname_Beckwith', 'surname_Goldenberg',
             'surname_Moor', 'surname_Chambers', 'surname_Hamalainen',
             'surname_Dick', 'surname_Taylor', 'surname_Doling', 'surname_Gordon',
             'surname_Beane', 'surname_Hippach', 'surname_Bishop',
             'surname_Mellinger', 'surname_Yarred', 
             'Pclass',
             'Age',
             'SibSp',
             'Parch',
             'qtd_same_ticket_bin',
             'passenger_fare',
             'distinction_in_name',
             'Cabin_Number',
             'sons',
             'parents',
             'relatives',
             'companions',
             'alone',
             'Without_Age',
             'Age_bin_custom_label',
             'genre',
             'Cabin_Letter_A',
             'Cabin_Letter_B',
             'Cabin_Letter_C',
             'Cabin_Letter_D',
             'Cabin_Letter_E',
             'Cabin_Letter_F',
             'Cabin_Letter_G',
             'Personal_Titles_Kid',
             'Personal_Titles_Miss',
             #'Personal_Titles_Mr',
             #'Personal_Titles_Mrs',
             'Personal_Titles_Royalty',
             'Personal_Titles_Technical',
             'Embarked_C',
             'Embarked_Q',
             'Embarked_S',
             'distinction_in_tikect_High',
             'distinction_in_tikect_Low',
             'distinction_in_tikect_Others',
             'distinction_in_tikect_PC'
    ]

    y_train = data.Survived[data.Survived>=0]
    scale = StandardScaler(with_std=False)
    df = pd.DataFrame(scale.fit_transform(data.loc[data.Survived>=0, cols]), columns= cols)
    features = "+".join(cols)
    df2 = pd.concat([y_train, df], axis=1)

    # get y and X dataframes based on this regression:
    y, X = dmatrices('Survived ~' + features, data = df2, return_type='dataframe')

    #Step 2: Calculate VIF Factors
    # For each X, calculate VIF and save in dataframe
    vif = pd.DataFrame()
    vif["VIF Factor"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    vif["features"] = X.columns

    #Step 3: Inspect VIF Factors
    display(vif.sort_values('VIF Factor'))
 ```
![image](https://user-images.githubusercontent.com/18244055/232052636-54fabcd7-4c04-4ef0-9d8e-df7e54b5faa9.png)
![image](https://user-images.githubusercontent.com/18244055/232052652-c865135e-0162-4586-938b-0a787ee11424.png)

 
Dai risultati, concludo che è possibile mantenere in sicurezza i manichini di Embarked, ma è necessario lavorare nelle restanti funzionalità in cui è indicato il VIF come inf. Puoi vedere che il surname_Alone ha un VIF di 2.2. Lo tratteremo come la nostra linea di base e lo escluderemo dalla nostra vestibilità. Questo viene fatto per prevenire la multicollinearità, o la trappola della variabile fittizia causata dall'inclusione di una variabile fittizia per ogni singola categoria. proviamo a rimuovere solo alone, che è abbastanza simile, e controlliamo se risolve gli altri manichini della sua categoria:

```
#Step 1: Remove one feature with VIF on Inf from the same category and run a multiple regression
cols.remove('alone')

y_train = data.Survived[data.Survived>=0]
scale = StandardScaler(with_std=False)
df = pd.DataFrame(scale.fit_transform(data.loc[data.Survived>=0, cols]), columns= cols)
features = "+".join(cols)
df2 = pd.concat([y_train, df], axis=1)

# get y and X dataframes based on this regression:
y, X = dmatrices('Survived ~' + features, data = df2, return_type='dataframe')

#Step 2: Calculate VIF Factors
# For each X, calculate VIF and save in dataframe
vif = pd.DataFrame()
vif["VIF Factor"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
vif["features"] = X.columns

#Step 3: Inspect VIF Factors
display(vif.sort_values('VIF Factor'))
```
![image](https://user-images.githubusercontent.com/18244055/232052764-64ff13bd-c42f-40b6-a846-bc090171c31c.png)
![image](https://user-images.githubusercontent.com/18244055/232052794-be889870-2365-48a2-a1d8-4c2e9a85f99f.png)

 
Per risolvere la Cabin_Letter_, possiamo provare a rimuovere solo la frequenza più bassa "A"(questa parte è fatta nella parte analisi dellla variabile) e vedere se possiamo accettare le VIF di altre cabine:

```
#Step 1: Remove one feature with VIF on Inf from the same category and run a multiple regression
    cols.remove('Cabin_Letter_A')

    y_train = data.Survived[data.Survived>=0]
    scale = StandardScaler(with_std=False)
    df = pd.DataFrame(scale.fit_transform(data.loc[data.Survived>=0, cols]), columns= cols)
    features = "+".join(cols)
    df2 = pd.concat([y_train, df], axis=1)

    # get y and X dataframes based on this regression:
    y, X = dmatrices('Survived ~' + features, data = df2, return_type='dataframe')

    #Step 2: Calculate VIF Factors
    # For each X, calculate VIF and save in dataframe
    vif = pd.DataFrame()
    vif["VIF Factor"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    vif["features"] = X.columns

    #Step 3: Inspect VIF Factors
    display(vif.sort_values('VIF Factor'))
 ```
![image](https://user-images.githubusercontent.com/18244055/232052899-c68cc0f4-2e85-45b3-8c33-c82b1df3b3cb.png)
![image](https://user-images.githubusercontent.com/18244055/232052922-fb8bc4d5-58b0-483b-9dc7-28aa9a8eb24f.png)

Ora il nostro focus è su un nome distinction, poiché "High" ha meno osservazioni(questa parte è stata fatta nella parte analisi delle varibili), proviamo a lasciarlo cadere e a rilasciare i contenitori di Parch e SibSp.

```
cols.remove('distinction_in_tikect_High')

    y_train = data.Survived[data.Survived>=0]
    scale = StandardScaler(with_std=False)
    df = pd.DataFrame(scale.fit_transform(data.loc[data.Survived>=0, cols]), columns= cols)
    features = "+".join(cols)
    df2 = pd.concat([y_train, df], axis=1)

    # get y and X dataframes based on this regression:
    y, X = dmatrices('Survived ~' + features, data = df2, return_type='dataframe')

    #Step 2: Calculate VIF Factors
    # For each X, calculate VIF and save in dataframe
    vif = pd.DataFrame()
    vif["VIF Factor"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    vif["features"] = X.columns

    #Step 3: Inspect VIF Factors
    display(vif.sort_values('VIF Factor'))
```
![image](https://user-images.githubusercontent.com/18244055/232053009-ad6d7470-879a-455f-8403-9588cf1dee0e.png)
![image](https://user-images.githubusercontent.com/18244055/232053030-3aeef50a-a2f4-445a-b44f-28c2b68896b3.png)

Come possiamo vedere, ora dobbiamo rimuoverne uno tra family, parch e SibSp. Nota che i non_relatives qtd_same_ticket_bin hanno già VIF relativamente accettabili. Il primo è calcolato direttamente dalla famiglia e il secondo è molto vicino come abbiamo visto. Quindi scartiamo la family.

```
cols.remove('family')

    y_train = data.Survived[data.Survived>=0]
    scale = StandardScaler(with_std=False)
    df = pd.DataFrame(scale.fit_transform(data.loc[data.Survived>=0, cols]), columns= cols)
    features = "+".join(cols)
    df2 = pd.concat([y_train, df], axis=1)

    # get y and X dataframes based on this regression:
    y, X = dmatrices('Survived ~' + features, data = df2, return_type='dataframe')

    #Step 2: Calculate VIF Factors
    # For each X, calculate VIF and save in dataframe
    vif = pd.DataFrame()
    vif["VIF Factor"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    vif["features"] = X.columns

    #Step 3: Inspect VIF Factors
    display(vif.sort_values('VIF Factor'))
```
![image](https://user-images.githubusercontent.com/18244055/232053120-f14237b5-8fa3-41b2-9d05-ca214661df94.png)
![image](https://user-images.githubusercontent.com/18244055/232053139-710e7a3f-99de-4556-8b13-84604416fe1f.png)

Sì, possiamo accettare e possiamo procedere al passaggio successivo.


**Feature Selection by Filter Methods**

I metodi di filtraggio utilizzano metodi statistici per la valutazione di un sottoinsieme di funzionalità e sono generalmente utilizzati come fase di preelaborazione. Questi metodi sono noti anche come selezione di funzionalità univariate, esaminano ciascuna funzionalità individualmente per determinare la forza della relazione della funzionalità con la variabile dipendente. Questi metodi sono semplici da eseguire e comprendere e in generale sono particolarmente utili per ottenere una migliore comprensione dei dati, ma non necessariamente per ottimizzare il set di funzionalità per una migliore generalizzazione.
Pertanto, le caratteristiche vengono selezionate sulla base dei loro punteggi in vari test statistici per la loro correlazione con la variabile di risultato. La correlazione è un termine soggettivo qui. Per indicazioni di base, è possibile fare riferimento alla tabella seguente per definire i coefficienti di correlazione.
 
![image](https://user-images.githubusercontent.com/18244055/232053216-cf5c70c3-f53f-44a9-803e-0f9805c8d91e.png)

Una cosa da tenere a mente è che i metodi di filtro non rimuovono la multicollinearità. Pertanto, è necessario gestire anche la multicollinearità delle funzionalità prima di eseguire il training dei modelli per i dati.
Ci sono molte diverse opzioni per la selezione univariata. Alcuni esempi sono:
* Classifica basata sul modello
* Informazione reciproca e coefficiente di informazione massima (MIC).

Non mi sono avvicinato a quest'ultimo, perché c'è stata qualche critica sul potere statistico di MIC, cioè la capacità di rifiutare l'ipotesi nulla quando l'ipotesi nulla è falsa. Questo può essere o meno un problema, a seconda del particolare set di dati e della sua rumorosità. Se sei interessato a questo, in Python, MIC è disponibile nella libreria di minepy.

**Feature Selection by Model based ranking**

Possiamo utilizzare un metodo di apprendimento automatico arbitrario per costruire un modello predittivo per la variabile di risposta utilizzando ogni singola caratteristica e misurare le prestazioni di ciascun modello.
In effetti, questo è già utilizzato con il coefficiente di correlazione di Pearson, poiché è equivalente al coefficiente di regressione standardizzato utilizzato per la previsione nella regressione lineare. Ma questo metodo non è utile per selezionare feature con relazione non lineare con variabile dipendente. Per questo, ci sono una serie di alternative, ad esempio metodi basati su alberi (alberi decisionali, foresta casuale), modelli lineari con espansione di base ecc. I metodi basati su alberi sono probabilmente tra i più facili da applicare, poiché possono modellare bene relazioni non lineari e non richiedono molta messa a punto. La cosa principale da evitare è **l'overfitting, quindi la profondità degli alberi dovrebbe essere relativamente piccola e dovrebbe essere applicata la convalida incrociata.**

```
rf = RandomForestClassifier(n_estimators=20, max_depth=4, random_state=101)
    scores = []
    for i in range(df.shape[1]):
         score = cross_val_score(rf, df.iloc[:, i:i+1], y_train, scoring="accuracy", cv=10)
         scores.append((round(np.mean(score), 3), cols[i]))
    MBR = pd.DataFrame(sorted(scores, reverse=True), columns=['Score', 'Feature'])
    g = MBR.iloc[:15, :].plot(x='Feature', kind='barh', figsize=(20,10), fontsize=12, grid=True)
    plt.show()
    MBR = MBR.iloc[:15, 1]
```
![image](https://user-images.githubusercontent.com/18244055/232053462-cd339378-adfd-4d65-b3d6-f053dbfd728f.png)
 
**Feature Selection by SelectKBest:**

Su scikit-learn troviamo una varietà di implementazioni orientate alle attività di classificazione per selezionare le funzionalità in base ai k punteggi più alti, vedi sotto alcuni di questi:

* f_classif calcola il valore F ANOVA per il campione fornito.
* chi2 calcola le statistiche del chi quadrato tra ogni caratteristica e classe non negativa.
* mutual_info_classif stima le informazioni reciproche per una variabile target discreta.

I metodi basati su F-test stimano il grado di dipendenza lineare tra due variabili casuali. D'altra parte, i metodi di informazione reciproca possono acquisire qualsiasi tipo di dipendenza statistica, ma essendo non parametrici richiedono più campioni per una stima accurata.
Un altro punto importante è se si utilizzano dati sparsi, ad esempio se continuiamo a considerare la codifica a caldo dei cognomi, chi2 e mutual_info_classif tratteranno i dati senza renderli densi.
Vediamo il SelectKBest di f_classif e chi2 per i nostri dati:

```
cols = pd.Index(cols)

skb = SelectKBest(score_func=f_classif, k=10)
skb.fit(df, y_train)

select_features_kbest = skb.get_support()
feature_f_clas = cols[select_features_kbest]
feature_f_clas_scores = [(item, score) for item, score in zip(cols, skb.scores_)]
print('Total features slected by f_classif Statistical Methods',len(feature_f_clas))
fig = plt.figure(figsize=(20,7))
f1 = fig.add_subplot(121)
g = pd.DataFrame(sorted(feature_f_clas_scores, key=lambda x: -x[1])[:len(feature_f_clas)], columns=['Feature','F-Calss Score']).\
plot(x='Feature', kind='barh', title= 'F Class Score', fontsize=18, ax=f1, grid=True)

scale = MinMaxScaler()
df2 = scale.fit_transform(data.loc[data.Survived>=0, cols])
skb = SelectKBest(score_func=chi2, k=10)
skb.fit(df2, y_train)
select_features_kbest = skb.get_support()
feature_chi2 = cols[select_features_kbest]
feature_chi2_scores = [(item, score) for item, score in zip(cols, skb.scores_)]
print('Total features slected by chi2 Statistical Methods',len(feature_chi2))
f2 = fig.add_subplot(122)
g = pd.DataFrame(sorted(feature_chi2_scores, key=lambda x: -x[1])[:len(feature_chi2)], columns=['Feature','Chi2 Score']).\
plot(x='Feature', kind='barh',  title= 'Chi2 Score', fontsize=18, ax=f2, grid=True)

SMcols = set(feature_f_clas).union(set(feature_chi2))
print("Extra features select by f_class:\n", set(feature_f_clas).difference(set(feature_chi2)), '\n')
print("Extra features select by chi2:\n", set(feature_chi2).difference(set(feature_f_clas)), '\n')
print("Intersection features select by f_class and chi2:\n",set(feature_f_clas).intersection(set(feature_chi2)), '\n')
print('Total number of features selected:', len(SMcols))
print(SMcols)

plt.tight_layout(); plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/232053617-ac2ac8c1-6306-451a-936d-6766df970f3a.png)

 
**Wrapper Methods**
Nei metodi wrapper, proviamo a utilizzare un sottoinsieme di funzionalità e ad addestrare un modello che le utilizza. Sulla base delle inferenze che traiamo dal modello precedente, decidiamo di aggiungere o rimuovere funzionalità dal tuo sottoinsieme. Il problema si riduce essenzialmente a un problema di ricerca.
I due principali svantaggi di questi metodi sono:

* Il crescente rischio di overfitting quando il numero di osservazioni è insufficiente.
* Questi metodi sono generalmente molto costosi dal punto di vista computazionale.

**Backward Elimination**

Nell'eliminazione all'indietro, iniziamo con tutte le funzionalità e rimuoviamo la funzionalità meno significativa ad ogni iterazione, migliorando le prestazioni del modello. Lo ripetiamo fino a quando non si osserva alcun miglioramento sulla rimozione delle funzionalità.
Vedremo di seguito l'implementazione della riga dell'eliminazione all'indietro, una da selezionare in base ai P-value e l'altra in base all'accuratezza di un modello che gli abbiamo presentato.

**Backward Elimination By P-values**

Ad esempio, se la correlazione è molto piccola e inoltre, il p-value è alto, il che significa che è molto probabile che si osservi tale correlazione su un set di dati di queste dimensioni per puro caso.
Ma devi stare attento a come interpreti la significatività statistica di una correlazione. Se il tuo coefficiente di correlazione è stato determinato come statisticamente significativo, ciò non significa che hai un'associazione forte. Verifica semplicemente l'ipotesi nulla che non vi sia alcuna relazione. Rifiutando l'ipotesi nulla, accetti l'ipotesi alternativa che afferma che esiste una relazione, ma senza informazioni sulla forza della relazione o sulla sua importanza.
Poiché la rimozione di diverse funzionalità dal set di dati avrà effetti diversi sul valore p per il set di dati, possiamo rimuovere diverse funzionalità e misurare il valore p in ciascun caso. Questi valori p misurati possono essere utilizzati per decidere se mantenere o meno una caratteristica.
Successivamente eseguiamo il test di una regressione logit per verificare il risultato e selezionare le caratteristiche in base al suo P-value:

```
logit_model=sm.Logit(y_train,df)
    result=logit_model.fit(method='bfgs', maxiter=2000)
    print(result.summary())
```
![image](https://user-images.githubusercontent.com/18244055/232053827-e5c62d19-47ae-49ce-a97a-62ce7705d31d.png)

Come previsto, i P-value  delle variabili dummies sono alti. Come prima, ho escluso una per una le funzionalità con il P-value più alto ed ho eseguito di nuovo fino a ottenere solo valori P inferiori a 0,1, ma qui utilizzo un processo di eliminazione all'indietro.

```
pv_cols = cols.values

def backwardElimination(x, Y, sl, columns):
    numVars = x.shape[1]
    for i in range(0, numVars):
        regressor = sm.Logit(Y, x).fit(method='bfgs', maxiter=2000, disp=False)
        maxVar = max(regressor.pvalues) #.astype(float)
        if maxVar > sl:
            for j in range(0, numVars - i):
                if (regressor.pvalues[j].astype(float) == maxVar):
                    columns = np.delete(columns, j)
                    x = x.loc[:, columns]
                    
    print(regressor.summary())
    print('\nSelect {:d} features from {:d} by best p-values.'.format(len(columns), len(pv_cols)))
    print('The max p-value from the features selecte is {:.3f}.'.format(maxVar))
    
    # odds ratios and 95% CI
    conf = np.exp(regressor.conf_int())
    conf['Odds Ratios'] = np.exp(regressor.params)
    conf.columns = ['2.5%', '97.5%', 'Odds Ratios']
    display(conf)
    
    return columns, regressor

SL = 0.1
df2 = scale.fit_transform(data.loc[data.Survived>=0, pv_cols])
df2 = pd.DataFrame(df2, columns = pv_cols)

pv_cols, Logit = backwardElimination(df2, y_train, SL, pv_cols)
```
![image](https://user-images.githubusercontent.com/18244055/232054023-59cdd77d-a762-4615-9e9f-11ff340c3f91.png)
![image](https://user-images.githubusercontent.com/18244055/232054111-9aa4f938-d293-4188-bdad-a8ec73933683.png)

Dai risultati possiamo evidenziare:
siamo molto fiduciosi su qualche relazione tra la probabilità di essere sopravvissuti:
* esiste una relazione inversa con classe, età e genre del passeggero.
* c'è un rapporto positivo, dal maggiore al basso, con non relatives, Kids, passenger_fare e distinzione a nome del passeggero.

Dal coefficiente:
* Non parenti, confermiamo che compagni o compagni di famiglia avevano maggiori possibilità di sopravvivere.
* Come abbiamo visto nell'EDA, i passeggeri che si sono imbarcati su S hanno avuto un tasso di mortalità più alto.
* Il modello è in grado di tradurre solo una singola retta per variabile, ovviamente ponderata dalle altre. Poi sottolinea che maggiore è il numero di passeggeri con lo stesso biglietto, maggiore è la probabilità di morte. Come si vede attraverso il biglietto EDA, questo è in parte vero, tuttavia, questo coefficiente non coglie adeguatamente il fatto che le possibilità di sopravvivenza aumentano da 1 a 3 passeggeri con lo stesso biglietto. Come puoi vedere sopra, il modello bilancia questo attraverso le variabili delle relazioni familiari. Tuttavia, questo è un buon esempio del perché non si dovrebbe ignorare la fase EDA e soprattutto non basarsi su una conclusione basata su un singolo fatto o punto di vista. Ricorda, i modelli non sono verità complete e possiedono precisione, sicurezza e accuratezza!

Prendi l'esponenziale di ciascuno dei coefficienti per generare gli odds ratio. Questo ti dice come un aumento o una diminuzione di 1 unità in una variabile influisce sulle probabilità di sopravvivenza. Ad esempio, possiamo aspettarci che le probabilità di sopravvivenza diminuiscano di circa il 69,5% se il passeggero si imbarca su S. Torna all'EDA imbarcato e osserva che questo colpisce il grafico a barre in pila.
Ti starai chiedendo, dopotutto, questo modello ha quanta precisione?
Sebbene non abbiamo eseguito la convalida incrociata o addirittura la divisione, diamo un'occhiata, riscattiamo le probabilità da essa generate e approfittiamo per vedere come possiamo tracciare i risultati dei modelli che restituiscono probabilità, così possiamo affinare la nostra percezione molto più che semplicemente valutare p-value, coefficienti, accuratezza, ecc.

```
pred = Logit.predict(df2[pv_cols])
train = data[data.Survived>=0]
train['proba'] = pred
train['Survived'] = y_train
y_pred = pred.apply(lambda x: 1 if x > 0.5 else 0)
print('Accurancy: {0:2.2%}'.format(accuracy_score(y_true=y_train, y_pred=y_pred)))

def plot_proba(continous, predict, discret, data):
    grouped = pd.pivot_table(data, values=[predict], index=[continous, discret], aggfunc=np.mean)
    colors = 'rbgyrbgy'
    for col in data[discret].unique():
        plt_data = grouped.ix[grouped.index.get_level_values(1)==col]
        plt.plot(plt_data.index.get_level_values(0), plt_data[predict], color=colors[int(col)])
    plt.xlabel(continous)
    plt.ylabel("Probabilities")
    plt.legend(np.sort(data[discret].unique()), loc='upper left', title=discret)
    plt.title("Probabilities with " + continous + " and " + discret)

fig = plt.figure(figsize=(20, 10))
ax = fig.add_subplot(231)
plot_proba('non_relatives', 'Survived', 'Pclass', train)
ax = fig.add_subplot(232)
plot_proba('non_relatives', 'Survived', 'genre', train)
ax = fig.add_subplot(233)
plot_proba('non_relatives', 'Survived', 'qtd_same_ticket_bin', train)
ax = fig.add_subplot(234)
plot_proba('qtd_same_ticket_bin', 'Survived', 'distinction_in_name', train)
ax = fig.add_subplot(235)
plot_proba('qtd_same_ticket_bin', 'Survived', 'Embarked_S', train)
ax = fig.add_subplot(235)
plot_proba('qtd_same_ticket_bin', 'Survived', 'Embarked_S', train)
ax = fig.add_subplot(236)
plot_proba('qtd_same_ticket_bin', 'Survived', 'parents', train)
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/232054347-1c5811b3-9046-4093-ac82-b421a90fa78f.png)
 

**Backward Elimination By Accuracy – A Sequential Backward Selection**

Gli algoritmi di selezione delle caratteristiche sequenziali sono una famiglia di algoritmi di ricerca avidi che vengono utilizzati per ridurre uno spazio delle caratteristiche d-dimensionale iniziale a un sottospazio delle caratteristiche k-dimensionali dove k < d. La motivazione dietro gli algoritmi di selezione delle caratteristiche è selezionare automaticamente un sottoinsieme di caratteristiche che sono più rilevanti per il problema per migliorare l'efficienza computazionale o ridurre l'errore di generalizzazione del modello rimuovendo le caratteristiche o il rumore irrilevanti, che possono essere utili per algoritmi che non lo fanno sostenere la regolarizzazione.
Gli algoritmi avidi effettuano scelte localmente ottimali in ogni fase di un problema di ricerca combinatoria e generalmente forniscono una soluzione non ottimale al problema in contrasto con algoritmi di ricerca esaustivi, che valutano tutte le possibili combinazioni e sono garantiti per trovare la soluzione ottimale. Tuttavia, in pratica, una ricerca esaustiva spesso non è computazionalmente fattibile, mentre gli algoritmi greedy consentono una soluzione meno complessa e computazionalmente più efficiente.
SBS mira a ridurre la dimensionalità del sottospazio delle caratteristiche iniziali con un decadimento minimo delle prestazioni del classificatore per migliorare l'efficienza computazionale. In alcuni casi, SBS può persino migliorare il potere predittivo del modello se un modello soffre di overfitting.
SBS rimuove in sequenza le funzionalità dal sottoinsieme di funzionalità completo finché il nuovo sottospazio di funzionalità non contiene il numero desiderato di funzionalità. Per determinare quale caratteristica deve essere rimossa in ogni fase, dobbiamo definire la funzione di criterio J che vogliamo minimizzare. Il criterio calcolato dalla funzione criterio può essere semplicemente la differenza di prestazione del classificatore dopo e prima della rimozione di una particolare caratteristica. Quindi la caratteristica da rimuovere in ogni fase può essere semplicemente definita come la caratteristica che massimizza questo criterio.
Dalle esecuzioni interattive, so già che devo rimuovere i cognomi con meno di 0,06 di correlazione.
Quindi, vediamo un esempio di SBS nei nostri dati:

```
class SBS():
    def __init__(self, estimator, k_features, scoring=accuracy_score, test_size=0.25, random_state=101):
        self.scoring = scoring
        self.estimator = clone(estimator)
        self.k_features = k_features
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=self.test_size, random_state=self.random_state)
        dim = X_train.shape[1]
        self.indices_ = list(range(dim))
        self.subsets_ = [self.indices_]
        score = self._calc_score(X_train, y_train, X_test, y_test, self.indices_)
        self.scores_ = [score]
        
        while dim > self.k_features:
            scores = []
            subsets = []
            for p in combinations(self.indices_, r=dim-1):
                score = self._calc_score(X_train, y_train, X_test, y_test, list(p))
                scores.append(score)
                subsets.append(list(p))
                
            best = np.argmax(scores)
            self.indices_ = subsets[best]
            self.subsets_.append(self.indices_)
            dim -= 1
            self.scores_.append(scores[best])
            
        self.k_score_ = self.scores_[-1]
        return self

    def transform(self, X):
        return X.iloc[:, self.indices_]
    
    def _calc_score(self, X_train, y_train, X_test, y_test, indices):
        self.estimator.fit(X_train.iloc[:, indices], y_train)
        y_pred = self.estimator.predict(X_test.iloc[:, indices])
        score = self.scoring(y_test, y_pred)
        return score
    
knn = KNeighborsClassifier(n_neighbors=3)
sbs = SBS(knn, k_features=1)
df2 = df.drop(['surname_Harper', 'surname_Beckwith', 'surname_Goldenberg',
                'surname_Moor', 'surname_Chambers', 'surname_Hamalainen',
                'surname_Dick', 'surname_Taylor', 'surname_Doling', 'surname_Gordon',
                'surname_Beane', 'surname_Hippach', 'surname_Bishop',
                'surname_Mellinger', 'surname_Yarred'], axis = 1)

sbs.fit(df2, y_train)

print('Best Score:',max(sbs.scores_))

k_feat = [len(k) for k in sbs.subsets_]
fig = plt.figure(figsize=(10,5))
plt.plot(k_feat, sbs.scores_, marker='o')
#plt.ylim([0.7, max(sbs.scores_)+0.01])
plt.xlim([1, len(sbs.subsets_)])
plt.xticks(np.arange(1, len(sbs.subsets_)+1))
plt.ylabel('Accuracy')
plt.xlabel('Number of features')
plt.grid(b=1)
plt.show()

print('First best accuracy with:\n',list(df.columns[sbs.subsets_[np.argmax(sbs.scores_)]]))

SBS = list(df.columns[list(sbs.subsets_[max(np.arange(0, len(sbs.scores_))[(sbs.scores_==max(sbs.scores_))])])])

print('\nBest accuracy with {0:2d} features:\n{1:}'.format(len(SBS), SBS))
```
![image](https://user-images.githubusercontent.com/18244055/232054469-9087de94-d981-4495-8f29-f9f242c0bb23.png)
![image](https://user-images.githubusercontent.com/18244055/232054504-1f203ed6-9bc4-445f-a15a-56ca0479bd9a.png)
 
 
**Select Features by Recursive Feature Elimination**

L'obiettivo di Recursive Feature Elimination (RFE) è selezionare le funzionalità considerando in modo ricorsivo insiemi di funzionalità sempre più piccoli.
RFE si basa sull'idea di costruire ripetutamente un modello e scegliere la caratteristica con le prestazioni migliori o peggiori, mettendo da parte la caratteristica e poi ripetendo il processo con il resto delle caratteristiche. Questo processo viene applicato fino all'esaurimento di tutte le funzionalità nel set di dati.

Un'altra opzione è Sequential Feature Selector (SFS) di mlxtend, una libreria Python separata progettata per funzionare bene con scikit-learn, fornisce anche una S che funziona in modo leggermente diverso.
RFE è computazionalmente meno complesso utilizzando i coefficienti di peso della funzionalità (ad es. Modelli lineari) o le funzionalità di importanza (algoritmi basati su alberi) per eliminare le funzionalità in modo ricorsivo, mentre gli SFS eliminano (o aggiungono) funzionalità in base a una metrica di prestazioni di regressione/classificatore definita dall'utente.

```
from sklearn.feature_selection import RFE

lr = LogisticRegression()
rfe = RFE(estimator=lr,  step=1)
rfe.fit(df, y_train)

FRFE = cols[rfe.ranking_==1]
print('\nFeatures selected:\n',FRFE)
print('\n Total Features selected:',len(FRFE))
```
![image](https://user-images.githubusercontent.com/18244055/232054623-66d45816-d363-41da-adfd-2dcfb649b6f0.png)
 

**Select Features by Embedded Methods**

Oltre al ritorno delle prestazioni stesse, alcuni modelli hanno nel loro processo interno alcuni passaggi per selezionare le caratteristiche che meglio si adattano alla loro proposta e restituiscono anche l'importanza delle caratteristiche. Pertanto, forniscono due metodi semplici per la selezione delle funzionalità e combinano le qualità dei metodi di filtro e wrapper.
Alcuni degli esempi più popolari di questi metodi sono LASSO, RIDGE, SVM, Alberi regolati, Algoritmo Memetic e Logit multinomiale casuale.
Nel caso di Random Forest, alcuni altri modelli si basano sugli alberi, abbiamo due approcci di base implementati nei pacchetti:
* Gini/Entropia Importanza o diminuzione media dell'impurità (MDI)
* Importanza della permutazione o diminuzione media dell'accuratezza
* Permutazione con funzioni ombra
* Gradient Boosting

Altri modelli hanno problemi di **multicollinearità** e l'aggiunta di ulteriori vincoli o penalità per la regolarizzazione. Quando ci sono più caratteristiche correlate, come nel caso di moltissimi set di dati di vita reale, il modello diventa instabile, il che significa che piccoli cambiamenti nei dati possono causare grandi cambiamenti nel modello, rendendo l'interpretazione del modello molto difficile sui termini di regolarizzazione.
Questo vale per i modelli di regressione come LASSO e RIDGE. Nei casi di classificazione, puoi utilizzare SGDClassifier dove puoi impostare il parametro di perdita su "log" per la regressione logistica o "cerniera" per SVM. In SGDClassifier puoi impostare la penalità su "l1", "l2" o "elasticnet", che è una combinazione di entrambi.
Iniziamo con maggiori dettagli ed esempi:

**Feature Selection by Mean Decrease Impurity**

Ci sono due cose da tenere a mente quando si utilizza la classifica basata sull'impurità:
* La selezione delle caratteristiche basata sulla riduzione delle impurità è orientata a preferire variabili con più categorie.
* Può portare alla conclusione errata che una delle caratteristiche sia un forte predittore mentre le altre nello stesso gruppo non sono importanti, mentre in realtà sono molto vicine in termini di relazione con la variabile indipendente.

Il secondo si riferisce a quando il set di dati ha due o più caratteristiche correlate, quindi dal punto di vista del modello, ognuna di queste caratteristiche correlate può essere utilizzata come predittore, senza alcuna preferenza concreta di una rispetto alle altre. Ma una volta utilizzato uno di essi, l'importanza degli altri viene notevolmente ridotta poiché effettivamente l'impurità che possono rimuovere viene già rimossa dalla prima funzione. Di conseguenza, avranno un'importanza riportata inferiore. Questo non è un problema quando si desidera utilizzare la selezione delle funzionalità per ridurre l'overfitting, poiché ha senso rimuovere le funzionalità che sono per lo più duplicate da altre funzionalità. Ma quando si interpretano i dati. L'effetto di questo fenomeno è in qualche modo ridotto grazie alla selezione casuale delle caratteristiche ad ogni creazione del nodo, ma in generale l'effetto non viene rimosso completamente.
Le foreste casuali sono una di queste, il motivo è perché le strategie basate sugli alberi utilizzate dalle foreste casuali si classificano naturalmente in base al modo in cui migliorano la purezza del nodo. Ciò significa una diminuzione dell'impurità su tutti gli alberi, dove per la classificazione è tipicamente l'impurità di Gini o il guadagno/entropia di informazioni e per *regressione è la varianza. Pertanto, durante l'addestramento di un albero, è possibile calcolare di quanto ciascuna caratteristica riduce l'impurità ponderata in un albero. Per una foresta, è possibile calcolare la media della diminuzione dell'impurità da ciascuna caratteristica e le caratteristiche vengono classificate in base a questa misura.
Le foreste casuali sono un metodo popolare per la classificazione delle caratteristiche, poiché sono così facili da applicare: in generale richiedono pochissima ingegneria delle caratteristiche e regolazione dei parametri e l'impurità di diminuzione media è esposta nella maggior parte delle librerie di foreste casuali. Ma vengono con i loro trucchi, specialmente quando si tratta di interpretazione dei dati. Con caratteristiche correlate, caratteristiche forti possono finire con punteggi bassi e il metodo può essere sbilanciato verso variabili con molte categorie. Finché i trucchi sono tenuti a mente, non c'è davvero alcun motivo per non provarli sui tuoi dati.
Loro, eseguiamo una rapida foresta casuale per selezionare le funzionalità più importanti:
```
rfc = RandomForestClassifier(n_estimators=20, max_depth=4, random_state=101)
rfc.fit(df, y_train)

feature_importances = [(feature, score) for feature, score in zip(cols, rfc.feature_importances_)]

MDI = cols[rfc.feature_importances_>0.010]
print('Total features slected by Random Forest:',len(MDI))

g = pd.DataFrame(sorted(feature_importances, key=lambda x: -x[1])[:len(MDI)], columns=['Feature','Importance']).\
plot(x='Feature', kind='barh', figsize=(20,7), fontsize=18, grid=True)
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/232054961-e7043e32-516b-468d-928b-6e028ffc4d83.png)

 
**Feature Selection by Mean Decrease Accuracy**

L'idea generale è di permutare i valori di ciascuna caratteristica e misurare quanto la permutazione diminuisce l'accuratezza del modello. Chiaramente, per la caratteristica non importante, la permutazione dovrebbe avere un effetto minimo o nullo sull'accuratezza del modello, mentre la permutazione della caratteristica importante dovrebbe ridurla in modo significativo.
Questo metodo non è esposto direttamente in sklearn, ma è semplice implementarlo. Inizia a registrare una precisione di base (classificatore) o un punteggio R2 (regressore) passando un set di convalida o i campioni out-of-bag (OOB) attraverso la foresta casuale. Permutare i valori di colonna di una singola funzione predittiva, quindi passare tutti i campioni di prova attraverso la foresta casuale e ricalcolare l'accuratezza o R2. L'importanza di tale caratteristica è la differenza tra la linea di base e il calo della precisione complessiva o R2 causato dalla permutazione della colonna. Il meccanismo di permutazione è molto più costoso dal punto di vista computazionale del meccanismo di diminuzione media delle impurità, ma i risultati sono più affidabili.
Il pacchetto rfpimp nella directory src lo ha fornito per Random Forest, vediamo:

```
X_train, X_test, y, y_test = train_test_split(df, y_train , test_size=0.20,  random_state=101)

# Add column of random numbers
X_train['random'] = np.random.random(size=len(X_train))
X_test['random'] = np.random.random(size=len(X_test))

rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, oob_score=True, random_state=101)
rf.fit(X_train, y)

imp = importances(rf, X_test, y_test, n_samples=-1) # permutation
MDA = imp[imp!=0].dropna().index
if 'random' in MDA:
   MDA =  MDA.drop('random')
print('%d features are selected.' % len(MDA))
plot_importances(imp[imp!=0].dropna(), figsize=(20,7))
```
![image](https://user-images.githubusercontent.com/18244055/232055061-05031417-0b03-42be-b4c1-3b71ed572139.png)


 
**Feature Selection by Permutation with Shadow Features**

Boruta permuta casualmente le variabili come fa Permutation Importance, ma esegue tutte le variabili contemporaneamente e concatena le funzionalità mescolate con quelle originali. Il risultato concatenato viene utilizzato per adattarsi al modello.
Daniel Homola, che ha anche scritto la versione Python di Boruta, BorutaPy, ha fornito una meravigliosa panoramica dell'algoritmo Boruta nel suo post sul blog
“Le caratteristiche mescolate (dette anche le caratteristiche delle ombre) sono fondamentalmente dei rumori con una distribuzione marginale identica rispetto alla caratteristica originale. Contiamo le volte in cui una variabile si comporta meglio del rumore "migliore" e calcoliamo la certezza che sia migliore del rumore (il valore p) o meno. Le caratteristiche che sono decisamente migliori sono contrassegnate come "confermate" e quelle che sono tranquillamente alla pari con i rumori sono contrassegnate come "rifiutate". Quindi rimuoviamo quelle funzionalità contrassegnate e ripetiamo il processo finché tutte le funzionalità non vengono contrassegnate o viene raggiunto un certo numero di iterazioni".
Sebbene Boruta sia un algoritmo di selezione delle funzionalità, possiamo utilizzare l'ordine di conferma/rifiuto come un modo per classificare l'importanza delle funzionalità.

```
# NOTE BorutaPy accepts numpy arrays only, hence the .values attribute
X = df.values
y = y_train.values.ravel()

# define random forest classifier, with utilising all cores and
# sampling in proportion to y labels
#rf = RandomForestClassifier(n_estimators=10, min_samples_leaf=5, n_jobs=-1, oob_score=True, random_state=101)
rf = ExtraTreesClassifier(n_estimators=100, max_depth=4, n_jobs=-1, oob_score=True, bootstrap=True, random_state=101)

# define Boruta feature selection method
feat_selector = BorutaPy(rf, n_estimators='auto', verbose=0, random_state=101)

# find all relevant features - 5 features should be selected
feat_selector.fit(X, y)

shadow = cols[feat_selector.support_]
# check selected features - first 5 features are selected
print('Features selected:',shadow)

# call transform() on X to filter it down to selected features
print('Data transformaded has %d features' % feat_selector.n_features_) #feat_selector.transform(X).shape[1])
print('Check the selector ranking:')
display(pd.concat([pd.DataFrame(cols, columns=['Columns']), 
           pd.DataFrame(feat_selector.ranking_, columns=['Rank'])], axis=1).sort_values(by=['Rank']))
    
```
 
![image](https://user-images.githubusercontent.com/18244055/232055179-407f393a-b378-4473-be50-613a100c4af2.png)
![image](https://user-images.githubusercontent.com/18244055/232055194-7eab56bb-73b9-4d84-8548-b0993a88a5b3.png)
![image](https://user-images.githubusercontent.com/18244055/232055210-7a313850-b1b4-4da7-a831-ad2c39fa4c86.png)


**Feature Selection by Gradient Boosting**

Sul modello XGBoost l'importanza è calcolata da:
* 'weight': il numero di volte in cui una funzione viene utilizzata per suddividere i dati in tutti gli alberi.
* 'gain': il guadagno medio in tutte le divisioni in cui viene utilizzata la funzione.
* 'cover': la copertura media in tutte le divisioni in cui viene utilizzata la funzione.
* 'total_gain': il guadagno totale in tutte le divisioni in cui viene utilizzata la funzione.
* 'total_cover': la copertura totale in tutte le divisioni in cui viene utilizzata la funzione.

La prima misura è split-based ed è molto simile a quella data da Gini Importance. Ma non tiene conto del numero di campioni.
La seconda misura è basata sul guadagno. È fondamentalmente lo stesso di Gini Importance implementato nei pacchetti R e in scikit-learn con l'impurità di Gini sostituita dall'obiettivo utilizzato dal modello di aumento del gradiente.
La copertina, implementata esclusivamente in XGBoost, sta contando il numero di campioni interessati dalle divisioni in base a una caratteristica.

```
get_score(fmap='', importance_type='weight')  
```

Ottieni l'importanza delle funzionalità di ciascuna funzionalità. Il tipo di importanza può essere definito come:

La misura predefinita di XGBoost e LightGBM è quella basata su split. Penso che questa misura sarà problematica se ci sono una o due funzionalità con segnali forti e alcune funzionalità con segnali deboli. Il modello sfrutterà le caratteristiche forti nei primi alberi e utilizzerà il resto delle caratteristiche per migliorare i residui. Le caratteristiche forti sembreranno non così importanti come lo sono in realtà. Mentre l'impostazione di un tasso di apprendimento più basso e l'arresto anticipato dovrebbero alleviare il problema, anche controllare la misura basata sul guadagno può essere una buona idea.
Tieni presente che queste misure sono calcolate esclusivamente utilizzando i dati di addestramento, quindi è possibile che una divisione non crei miglioramenti sull'obiettivo nel set di controllo. Questo problema è più grave che nella foresta casuale poiché i modelli di aumento del gradiente sono più inclini a un adattamento eccessivo.
I punteggi di importanza delle funzionalità possono essere utilizzati per la selezione delle funzionalità in scikit-learn.
Questo viene fatto utilizzando la classe SelectFromModel che accetta un modello e può trasformare un set di dati in un sottoinsieme con le funzionalità selezionate.
Questa classe può utilizzare un modello addestrato precedente, ad esempio uno addestrato sull'intero set di dati di addestramento. Può quindi utilizzare una soglia per decidere quali funzionalità selezionare. Questa soglia viene utilizzata quando si chiama il metodo transform() sull'istanza SelectFromModel per selezionare in modo coerente le stesse funzionalità nel set di dati di addestramento e nel set di dati di test.

```
warnings.filterwarnings(action='ignore', category=DeprecationWarning)

    # split data into train and test sets
    X_train, X_test, y, y_test = train_test_split(df, y_train, test_size=0.30, random_state=101)

    # fit model on all training data
    model = XGBClassifier(importance_type='gain', scale_pos_weight=((len(y)-y.sum())/y.sum()))
    model.fit(X_train, y)
    fig=plt.figure(figsize=(20,5))
    ax = fig.add_subplot(121)
    g = plot_importance(model, height=0.5, ax=ax)

    # Using each unique importance as a threshold
    thresholds = np.sort(np.unique(model.feature_importances_)) #np.sort(model.feature_importances_[model.feature_importances_>0])
    best = 0
    colsbest = 31
    my_model = model
    threshold = 0

    for thresh in thresholds:
        # select features using threshold
        selection = SelectFromModel(model, threshold=thresh, prefit=True)
        select_X_train = selection.transform(X_train)
        # train model
        selection_model = XGBClassifier(importance_type='gain', scale_pos_weight=((len(y)-y.sum())/y.sum()))
        selection_model.fit(select_X_train, y)
        # eval model
        select_X_test = selection.transform(X_test)
        y_pred = selection_model.predict(select_X_test)
        predictions = [round(value) for value in y_pred]
        accuracy = accuracy_score(y_test, predictions)
        print("Thresh={:1.3f}, n={:d}, Accuracy: {:2.2%}".format(thresh, select_X_train.shape[1], accuracy))
        if (best <= accuracy):
            best = accuracy
            colsbest = select_X_train.shape[1]
            my_model = selection_model
            threshold = thresh
            
    ax = fig.add_subplot(122)
    g = plot_importance(my_model,height=0.5, ax=ax, 
                        title='The best accuracy: {:2.2%} with {:d} features'.\
                        format(best, colsbest))

    feature_importances = [(score, feature) for score, feature in zip(model.feature_importances_, cols)]
    XGBest = pd.DataFrame(sorted(sorted(feature_importances, reverse=True)[:colsbest]), columns=['Score', 'Feature'])
    g = XGBest.plot(x='Feature', kind='barh', figsize=(20,7), fontsize=14, grid= True,
         title='Original feature importance from selected features')
    plt.tight_layout(); plt.show()
    XGBestCols = XGBest.iloc[:, 1].tolist()

```
![image](https://user-images.githubusercontent.com/18244055/232055472-adfb9dfa-a686-4187-841a-506fec9741dd.png)

 
**Feature Selection by Regularized Models**
La regolarizzazione è un metodo per aggiungere ulteriori vincoli o penalità a un modello, con l'obiettivo di prevenire l'overfitting e migliorare la generalizzazione. Invece di minimizzare una funzione di perdita E(X,Y), la funzione di perdita da minimizzare diventa E(X,Y)+α∥w∥, dove w è il vettore dei coefficienti del modello, ∥⋅∥ è tipicamente la norma L1 o L2 e α è un parametro tunable free, che specifica la quantità di regolarizzazione (quindi α=0 implica un modello non regolato). I due metodi di regolarizzazione ampiamente utilizzati sono la regolarizzazione L1 e L2, chiamata anche lazo e ridge.
I modelli regolarizzati sono un potente insieme di strumenti per l'interpretazione e la selezione delle caratteristiche. Lasso produce soluzioni sparse e come tale è molto utile selezionare un forte sottoinsieme di funzionalità per migliorare le prestazioni del modello. Ridge d'altra parte può essere utilizzato per l'interpretazione dei dati grazie alla sua stabilità e al fatto che le caratteristiche utili tendono ad avere coefficienti diversi da zero. Poiché la relazione tra la variabile di risposta e le caratteristiche è spesso non lineare, l'espansione di base può essere utilizzata per convertire le caratteristiche in uno spazio più adatto, mantenendo i semplici modelli lineari pienamente applicabili.
Vediamo l'SGDClassifier che ha implementato questo concetto per i casi di classificazione e per affrontare l'asimmetria del nostro set di dati in termini di etichette utilizziamo il parametro **class_weight** di SGDCassifier e lo impostiamo su **"balanced"**:

```
X_train, X_test, y, y_test = train_test_split(df, y_train , test_size=0.20,  random_state=101)

    # Add column of random numbers
    X_train['random'] = np.random.random(size=len(X_train))
    X_test['random'] = np.random.random(size=len(X_test))

    svm = SGDClassifier(penalty='elasticnet', class_weight='balanced', n_jobs = - 1, random_state=101)
    svm.fit(X_train, y)

    imp = importances(svm, X_test, y_test, n_samples=-1) # permutation
    RM = imp[imp!=0].dropna().index
    if 'random' in RM:
        RM = RM.drop('random')
        
    print('%d features are selected.' % len(RM))
    plot_importances(imp[imp!=0].dropna(), figsize=(20,7)
```
 
![image](https://user-images.githubusercontent.com/18244055/232055693-f38c1d93-5edf-4be7-bc72-e390119e1ce8.png)

**Combine Features Selection Methods**
Poiché ogni modello di apprendimento automatico trae vantaggio dall'uno o dall'altro insieme di funzionalità selezionate, a seconda del proprio metodo, e il nostro set di dati presenta infatti poche funzionalità, poiché per prima cosa abbiamo rimosso il collineare e il multilineare con la correlazione più alta e il più alto grado di FIV che rappresenta un rischio per il nostro modello, ora possiamo unire tutte le caratteristiche selezionate in un insieme unico e controllare quali caratteristiche vengono elette esclusivamente con un metodo unico.

```
bcols = set(pv_cols).union(set(FRFE)).union(set(MDI)).union(set(MDA)).union(set(MBR)).union(set(SMcols)).union(set(RM)).\
        union(set(XGBestCols)).union(set(SBS))
print("Extra features select by RFE:", set(FRFE).difference(set(pv_cols).union(set(MDI)).union(set(MDA)).union(set(MBR)).union(set(RM)).\
                                                            union(set(SMcols)).union(set(XGBestCols)).union(set(SBS))), '\n')
print("Extra features select by pv_cols:", set(pv_cols).difference(set(FRFE).union(set(MDI)).union(set(MDA)).union(set(MBR)).union(set(SMcols)).\
                                              union(set(RM)).union(set(XGBestCols)).union(set(SBS))), '\n')
print("Extra features select by Statistical Methods:", set(SMcols).difference(set(pv_cols).union(set(FRFE)).union(set(MDI)).\
                                                         union(set(MDA)).union(set(MBR)).union(set(RM)).\
                                                        union(set(XGBestCols)).union(set(SBS))), '\n')
print("Extra features select by MDI:", set(MDI).difference(set(pv_cols).union(set(FRFE)).union(set(MDA)).union(set(MBR)).\
                                          union(set(SMcols)).union(set(RM)).union(set(XGBestCols)).union(set(SBS))), '\n')
print("Extra features select by MDA:", set(MDA).difference(set(pv_cols).union(set(FRFE)).union(set(MDI)).union(set(MBR)).\
                                          union(set(SMcols)).union(set(RM)).union(set(XGBestCols)).union(set(SBS))), '\n')
print("Extra features select by MBR:", set(MBR).difference(set(pv_cols).union(set(FRFE)).union(set(MDI)).union(set(MDA)).\
                                          union(set(SMcols)).union(set(RM)).union(set(XGBestCols)).union(set(SBS))), '\n')
print("Extra features select by RM:", set(RM).difference(set(pv_cols).union(set(FRFE)).union(set(MDI)).union(set(MDA)).\
                                          union(set(SMcols)).union(set(MBR)).union(set(XGBestCols)).union(set(SBS))), '\n')
print("Extra features select by XGBestCols:", set(XGBestCols).difference(set(pv_cols).union(set(FRFE)).union(set(MDI)).union(set(MDA)).\
                                          union(set(SMcols)).union(set(MBR)).union(set(RM)).union(set(SBS))), '\n')
print("Extra features select by SBS:", set(SBS).difference(set(pv_cols).union(set(FRFE)).union(set(MDI)).union(set(MDA)).\
                                          union(set(SMcols)).union(set(MBR)).union(set(RM)).union(set(XGBestCols))), '\n')
print("Intersection features:",set(MDI).intersection(set(SMcols)).intersection(set(FRFE)).intersection(set(pv_cols)).\
                                  intersection(set(RM)).intersection(set(MDA)).intersection(set(MBR)).\
                                  intersection(set(XGBestCols)).intersection(set(SBS)), '\n')
print('Total number of features selected:', len(bcols))
print(bcols)
print('\n{0:2d} features removed if use the union of selections:\n{1:}'.format(len(cols.difference(bcols)), cols.difference(bcols)))
```
![image](https://user-images.githubusercontent.com/18244055/232055864-0e824cf4-bc42-4f84-9634-6b32a07abedf.png)
 

**Chose The Features From The Selection Methods**

Come puoi vedere i metodi hanno scelto alcune caratteristiche diverse che, se consideriamo l'intersezione, non rimane nulla e se l'unione rimuove solo otto caratteristiche. Come previsto, non possiamo creare una strategia univoca, la scelta giusta dipende dal tuo proposta e il rispettivo modello che gestirai.
Dal momento che abbiamo poche caratteristiche, poiché non consideriamo tutti i risultati della codifica a caldo dei cognomi, possiamo provare alcuni modelli con insiemi diversi e verificare l'influenza nei risultati, come abbiamo fatto sui metodi che selezionando in base all'accuratezza del modello. D'altra parte, possiamo effettuare la selezione delle caratteristiche come parte della pipeline del modello e selezionare le caratteristiche in base alle migliori per il rispettivo modello. Ciò consente diverse strategie, compreso l'uso di metodi per dati sparsi e quindi valutare i cognomi, o metodi che applicano la regolarizzazione nei dati da sottoporre a modelli che non hanno termini di regolarizzazione.
Per l'invio, ho già eseguito più volte e ho scelto di inviare. Qui per semplicità, ho scelto il risultato iniziale con solo drop collinearity e multicollinearity, ed ho effettuato la selezione nelle pipeline, ma dobbiamo prima controllare cosa possiamo ottenere dalle tecniche di riduzione dimensionale.

**Correlazione con variabile Target **
La correlazione di spearman funziona anche con  variabili categoriche ,però su apple va ,su foundry no

```
import pandas as pd
import scipy 
import numpy as np
import scipy.stats as t
def corr_feature_1(per_analisi):
    
    df = per_analisi.limit(10000).toPandas()
    mid = df['label']
    df.drop(labels=['label'], axis=1, inplace = True)
    df.insert(len(df.columns), 'label', mid) # la metto per ultima altrimenti non ti restituisce giusto il dataframes della correlazione
    spearman,spearman_p_value = scipy.stats.spearmanr(df.drop('label', axis =1), df.label)
    spearman = pd.DataFrame(spearman.reshape(-1,len(df.columns)), columns=df.columns, index=df.columns)
    aa = spearman['label'].reset_index()
    aa.columns = ['variabili','correlazione']
    return spark.createDataFrame(aa
                      # np.absolute
    )
 ```
   
Provato sul dataset con anche le variabili categoriche,però ho dovuto abbasare molto il numero dei record 10.000.
Usa altrimenti per correlazione con variabile target


**Categorical Feature Selection via Chi-Square**

https://towardsdatascience.com/categorical-feature-selection-via-chi-square-fc558b09de43
Nel nostro lavoro quotidiano di scienza dei dati, spesso incontriamo caratteristiche categoriche. Alcune persone sarebbero confuse su come gestire queste caratteristiche, soprattutto quando si vuole creare un modello di previsione in cui quei modelli sono fondamentalmente un'equazione che accetta il numero, non una categoria.
Un modo è quello di codificare tutta la variabile di categoria usando il metodo OneHotEncoding (codificare tutta la classe categoriale in valori numerici 0 e 1, dove 0 media assente e 1 è presente).
 
![image](https://user-images.githubusercontent.com/18244055/232056080-7fcb0c1e-0cd1-41e5-9d80-f1a74a48728a.png)

Questo metodo è preferibile da molti in quanto le informazioni sono ancora presenti ed è facile capire il concetto. La caduta è quando si possiedono molte caratteristiche categoriche ad alta cardinalità, il numero delle caratteristiche dopo il processo **OneHotEncoding sarebbe enorme. Perché non vogliamo molte caratteristiche nel nostro dataset formativo? È per la maledizione della dimensionalità.**
 
![image](https://user-images.githubusercontent.com/18244055/232056472-855cc75a-873e-4d29-b4b4-38a48b55553b.png)

Mentre l'aggiunta di caratteristiche potrebbe diminuire l'errore nel nostro modello di previsione, esso diminuirebbe solo fino a un certo numero di caratteristiche, dopo di che l'errore aumenterebbe di nuovo. Questo è il concetto della maledizione della dimensionalità.
Molti modi per alleviare questo problema, ma una delle mie tecniche per andare avanti è la selezione delle caratteristiche attraverso il test di indipendenza del Chi-Square.

**Chi-Square Test of Independence**

Il test del Chi-quadrato di indipendenza viene utilizzato per determinare se esiste una relazione significativa tra due variabili categoriche (nominali). Significa che il Test Chi-quadrato dell'Indipendenza è un test di verifica delle ipotesi con 2 ipotesi presenti; l'Ipotesi Nulla e l'Ipotesi Alternativa. L'ipotesi è scritta qui sotto.
* Ipotesi nulla (H0): Non c'è relazione tra le variabili
* Ipotesi alternativa (H1): C'è una relazione tra le variabili
Proprio come ogni test statistico, lo testiamo con il valore p scelto (spesso è 0,05). Se il valore p è significativo, possiamo respingere l'ipotesi nulla e sostenere che i risultati confermano l'ipotesi alternativa. Non mi soffermerei molto sulla teoria statistica, in quanto lo scopo di questo articolo è quello di mostrare come la selezione delle caratteristiche tramite il test del Chi-Square funziona per l'uso pratico.
Per esempio, lavorerei con un dataset di Kaggle per problemi di classificazione. Qui, il dataset che include varie variabili numeriche, ordinali e nominali come indicato di seguito (ai fini dell'articolo, lascerei tutti i valori Null che in realtà necessitano di un'altra analisi).

```
import pandas as pd
loan = pd.read_csv('loan_data_set.csv')

#Dropping the uninformative feature
loan.drop('Loan_ID')

#Transform the numerical feature into categorical feature
loan['Loan_Amount_Term'] = loan['Loan_Amount_Term'].astype('object')
loan['Credit_History'] = loan['Credit_History'].astype('object')

#Dropping all the null value
loan.dropna(inplace = True)

#Getting all the categorical columns except the target
categorical_columns = loan.select_dtypes(exclude = 'number').drop('Loan_Status', axis = 1).columns

loan.info()
```
 
![image](https://user-images.githubusercontent.com/18244055/232056621-05133e44-b543-4519-bfd3-68b914ebe228.png)

Nel test del Chi-Square, visualizziamo i dati in formato cross-tabulation (contingency) con ogni riga che rappresenta un livello (gruppo) per una variabile e ogni colonna che rappresenta un livello (gruppo) per un'altra variabile. Cerchiamo di creare una tabella di crosstabulation tra le colonne Genere e Loan_Status.

```
pd.crosstab(loan['Gender'], loan['Loan_Status'])
```

![image](https://user-images.githubusercontent.com/18244055/232056694-7bd2d74c-80f9-466d-b4cd-3287d29c46e4.png)

 
Ora, proviamo ad usare il test del Chi-Square per testare la relazione tra queste 2 caratteristiche. Per fortuna la libreria di python scipy contiene già la funzione di test da utilizzare.
```
# Import the function
from scipy.stats import chi2_contingency

#Testing the relationship
chi_res = chi2_contingency(pd.crosstab(loan['Loan_Status'], loan['Gender']))
print('Chi2 Statistic: {}, p-value: {}'.format(chi_res[0], chi_res[1]))
```
![image](https://user-images.githubusercontent.com/18244055/232056797-bd437f2e-1ce3-40b5-8cc3-de04329d9b57.png)


Se scegliamo il nostro livello di p-value a 0,05, poiché il risultato del test di p-valore è superiore a 0,05 non riusciamo a rifiutare l'Ipotesi Nulla. Ciò significa che non c'è alcuna relazione tra la funzione Genere e Loan_Status basata sul test Chi-Square dell'indipendenza.
Potremmo provare ad utilizzare questo test con tutte le caratteristiche categoriche presenti.
```
chi2_check = []
for i in categorical_columns:
    if chi2_contingency(pd.crosstab(loan['Loan_Status'], loan[i]))[1] < 0.05:
        chi2_check.append('Reject Null Hypothesis')
    else:
        chi2_check.append('Fail to Reject Null Hypothesis')
res = pd.DataFrame(data = [categorical_columns, chi2_check] 
             ).T 
res.columns = ['Column', 'Hypothesis']
print(res)
```
![image](https://user-images.githubusercontent.com/18244055/232056859-bb080a9c-c9b9-4644-ae2a-83aebe0f09cc.png)


**Post Hoc Testing**

Il test del Chi-quadrato di indipendenza è un test omnibus, il che significa che verifica i dati nel loro insieme. Se abbiamo più classi all'interno di una categoria, non saremmo in grado di dire facilmente quale classe delle caratteristiche è responsabile della relazione se la tabella Chi-quadrato è più grande di 2×2. Per individuare quale classe è responsabile, abbiamo bisogno di un test post hoc.
Per condurre test multipli 2×2 Chi-quadrato di indipendenza, dobbiamo raggruppare le caratteristiche di ogni test in una classe di categoria rispetto alle altre. Per fare questo, potremmo applicare OneHotEncoding ad ogni classe e creare una nuova tabella a schede incrociate con l'altra caratteristica.
Per esempio, proviamo a fare un test post hoc per la funzione Property_Area. Per prima cosa, dobbiamo fare OneHotEncoding alla funzione Property_Area.
```
property_dummies = pd.get_dummies(data = loan[['Property_Area', 'Loan_Status']], columns = ['Property_Area'])
```
![image](https://user-images.githubusercontent.com/18244055/232056986-ad71d774-610f-491a-b23c-dd9649667ac0.png)

Successivamente, creiamo la tabella cross-tab per ciascuna delle classi Property_Area rispetto al target Loan_Status.
```
#Example
pd.crosstab(property_dummies['Loan_Status'], property_dummies['Property_Area_Rural'])
```
![image](https://user-images.githubusercontent.com/18244055/232057239-e62709ae-8a2a-4e94-82f3-f54bf5ecb7e5.png)

Potremmo quindi fare un test di indipendenza Chi-Square a questa coppia.

![image](https://user-images.githubusercontent.com/18244055/232058147-a6128ad9-8811-449d-a194-7e94ff05a4b0.png)

Tuttavia, c'è qualcosa da ricordare. Confrontando più classi l'una contro l'altra, il tasso di errore di un composto falso positivo con ogni test sarebbe il tasso di errore di un composto falso positivo. Per esempio, se scegliamo il nostro primo test al livello p-valore 0,05 significa che c'è una probabilità del 5% di un falso positivo; se abbiamo più classi, il test dopo di ciò aggraverebbe l'errore con la possibilità di diventare il 10% di un falso positivo, e così via. Ad ogni test successivo, il tasso di errore aumenterebbe del 5%. Nel nostro caso di cui sopra, abbiamo avuto 3 confronti a coppie. Ciò significa che il nostro test del Chi-quadro avrebbe un tasso di errore del 15%. Significa che il nostro p-valore di prova sarebbe pari a 0,15, che è abbastanza alto.
In questo caso, potremmo utilizzare il metodo Bonferroni-adjusted per correggere il valore p che utilizziamo. Regoliamo il nostro valore P in base al numero di confronti a coppie che vogliamo fare. La formula è p/N, dove p= il valore p del test originale e N= il numero di confronti pianificati a coppie. Per esempio, nel nostro caso, sopra abbiamo 3 classi all'interno della caratteristica Property_Area; il che significa che avremmo 3 confronti a coppie se testiamo tutte le classi contro la caratteristica Loan_Status. Il nostro valore P sarebbe 0,05/3 = 0,0167
Utilizzando il valore P regolato, abbiamo potuto testare tutti i risultati precedentemente significativi per vedere quale classe è responsabile della creazione di una relazione significativa.

```
check = {}
for i in res[res['Hypothesis'] == 'Reject Null Hypothesis']['Column']:
    dummies = pd.get_dummies(loan[i])
    bon_p_value = 0.05/loan[i].nunique()
    for series in dummies:
        if chi2_contingency(pd.crosstab(loan['Loan_Status'], dummies[series]))[1] < bon_p_value:
            check['{}-{}'.format(i, series)] = 'Reject Null Hypothesis'
        else:
            check['{}-{}'.format(i, series)] = 'Fail to Reject Null Hypothesis'
res_chi_ph = pd.DataFrame(data = [check.keys(), check.values()]).T
res_chi_ph.columns = ['Pair', 'Hypothesis']
res_chi_ph
```
![image](https://user-images.githubusercontent.com/18244055/232058266-4f61fd61-d364-45b1-9f25-941b3eb10fcd.png)
 
Qui includo anche la funzione binaria per il confronto a coppie. Come possiamo vedere, molte delle classi non sono in realtà significative. Anche il Loan_Amount_Term che in precedenza era significativo prima del test post hoc ha dato come risultato tutte le classi non sono significative.
Utilizzando il P-value regolato, abbiamo potuto testare tutti i risultati precedentemente significativi per vedere quale classe è responsabile della creazione di una relazione significativa.

**Prediction Model**
Lo scopo di questa tecnica di selezione delle caratteristiche è di vedere come influisce sul nostro modello di previsione. Utilizziamo il modello più semplice; la Regressione Logistica come modello di riferimento. Per prima cosa, userei tutti i dati e vedrei le prestazioni del modello nella fase iniziale. Qui considero tutti i dati categorici come nominali (anche i dati ordinali).

```
#OneHotEncoding all the categorical variable except the target; Also drop_first = True to avoid multicollinearity for Logistic Regression

data_log = pd.get_dummies(data = loan, columns = loan.select_dtypes(exclude = 'number').drop('Loan_Status', axis =1).columns, drop_first =True)

#Change the class into numerical value

data_log['Loan_Status'] = data_log['Loan_Status'].apply(lambda x: 0 if x == 'N' else 1)

#Splitting the data into Training and Test data

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(data_log.drop('Loan_Status', axis =1), data_log['Loan_Status'], test_size = 0.30, random_state = 101)

#Creating the prediction model
from sklearn.linear_model import LogisticRegression
log_model = LogisticRegression(max_iter = 1000)
log_model.fit(X_train, y_train)

#Performance Check
from sklearn.metrics import classification_report, confusion_matrix, roc_curve,auc, accuracy_score

predictions = log_model.predict(X_test)
print(accuracy_score(y_test, predictions))
Out: 0.7708333333333334
print(classification_report(y_test,predictions))
```
![image](https://user-images.githubusercontent.com/18244055/232058874-a61093d9-9db6-4d40-98ce-bab970b08f95.png)

```
#Creating the ROC-AUC plot
preds = log_model.predict_proba(X_test)[:,1]
fpr, tpr, threshold = roc_curve(y_test, preds)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(10,8))
plt.title('Receiver Operator Characteristic')
plt.plot(fpr, tpr, 'b', label = 'AUC = {}'.format(round(roc_auc, 2)))
plt.legend(loc = 'lower right')
plt.plot([0,1], [0,1], 'r--')
plt.xlim([0,1])
plt.ylim([0,1])
plt.ylabel('True Positive Rate')
plt.xlabel('False Positive Rate')
plt.show()
```
 
![image](https://user-images.githubusercontent.com/18244055/232058995-430bcb7c-f16e-49a8-8257-9374261ae456.png)

Sopra c'è la performance del modello se utilizziamo tutti i dati, confrontiamola con i dati che abbiamo selezionato tramite il Chi-Square Test of Independence.

```
#Get the list of all the significant pairwise
significant_chi = []
for i in res_chi[res_chi['Hypothesis'] == 'Reject Null Hypothesis']['Pair']:
    significant_chi.append('{}_{}'.format(i.split('-')[0],i.split('-')[1]))
#Drop the data with duplicate information
for i in ['Married_No', 'Credit_History_0.0']:
    significant_chi.remove(i)
#Including the numerical data, as I have not analyze any of this feature
for i in loan.select_dtypes('number').columns:
    significant_chi.append(i)
print(significant_chi)
Out: ['Married_Yes', 'Credit_History_1.0','Property_Area_Semiurban',
 'ApplicantIncome','CoapplicantIncome', 'LoanAmount']
```

In precedenza, se utilizziamo tutti i dati così come sono, ci ritroviamo con 21 variabili indipendenti. Con la selezione delle caratteristiche, abbiamo solo 6 caratteristiche con cui lavorare. Non rifarei la suddivisione del test del treno perché voglio testare i dati con gli stessi dati di allenamento e i dati di prova. Vediamo come sono le prestazioni del nostro modello con queste caratteristiche selezionate.

```
#Training the model only with the significant features and the numerical features
log_model = LogisticRegression(max_iter = 1000)
log_model.fit(X_train[significant_chi], y_train)
#Metrics check
predictions = log_model.predict(X_test[significant_chi])
print(accuracy_score(y_test, predictions))
Out: 0.7847222222222222
print(classification_report(y_test,predictions))
```

![image](https://user-images.githubusercontent.com/18244055/232059178-01beef41-fae9-4286-9e13-c4169f7a6f1c.png)
![image](https://user-images.githubusercontent.com/18244055/232059203-e22f171d-925b-485f-9301-5491e9557e2a.png)


**Conclusion**

Dal punto di vista metrico, il modello con le caratteristiche selezionate sta andando leggermente meglio di quello addestrato con tutte le caratteristiche. Teoricamente parlando, potrebbe accadere perché eliminiamo tutto il rumore nei dati e finiamo solo con lo schema più importante. Anche se non abbiamo ancora analizzato i dati numerici che potrebbero essere importanti. Nel complesso, ho dimostrato che con la prova di indipendenza del Chi-Square potremmo finire solo con le caratteristiche categoriche più importanti.



**8.Selezione delle Variabili prima del modello**
Usiamo la selezione delle features per selezionare le features utili al modello. Le features irrilevanti possono avere un effetto negativo su un modello. Le features correlate possono rendere instabili o difficili da interpretare i coefficienti di regressione (o l'importanza delle caratteristiche nei modelli ad albero).
La maledizione della dimensionalità è un'altra questione da considerare. Man mano che aumenti il numero di dimensioni dei tuoi dati, diventa più scarso. Ciò può rendere difficile estrarre un segnale a meno che non si disponga di più dati. I calcoli dei vicini tendono a perdere la loro utilità man mano che vengono aggiunte più dimensioni.  
Inoltre, il tempo di allenamento è di solito una funzione del numero di colonne (e talvolta è peggiore di quello lineare). Se puoi essere conciso e preciso con le tue colonne, puoi avere un modello migliore in meno tempo. Esamineremo alcuni esempi utilizzando il set di dati agg_df dell'ultimo capitolo. Ricorda che questo è il set di dati Titanic con alcune colonne extra per informazioni sulla cabina. Poiché questo set di dati sta aggregando valori numerici per ogni cabina, mostrerà molte correlazioni. Altre opzioni includono PCA e guarderemo la .feature_importances_di un classificatore ad albero.  
  
**1.Colonne Collineari**
È possibile utilizzare la funzione correlated_columns precedentemente definita o eseguire il codice seguente per trovare colonne con un coefficiente di correlazione pari a .95 o superiore:  

```
>>> limit = 0.95
>>> corr = agg_df.corr()
>>> mask = np.triu(
...     np.ones(corr.shape), k=1
... ).astype(bool)
>>> corr_no_diag = corr.where(mask)
>>> coll = [
...     c
...     for c in corr_no_diag.columns
...     if any(abs(corr_no_diag[c]) > threshold)
... ]
>>> coll
['pclass_min', 'pclass_max', 'pclass_mean',
 'sibsp_mean', 'parch_mean', 'fare_mean',
 'body_max', 'body_mean', 'sex_male', 'embarked_S']
```

Il visualizzatore Yellowbrick Rank2 , mostrato in precedenza, traccia una mappa termica delle correlazioni.  

Il pacchetto rfpimp ha una visualizzazione di multicollinearità . La funzione plot_dependence_heatmap crea una Random Forest per ogni colonna numerica dalle altre colonne in un set di dati di train. Il valore di dipendenza è il punteggio R2 dalle stime out-of-bag (OOB) per prevedere quella colonna (vedere la Figura 8-1 ).       
Il modo suggerito per utilizzare questo diagramma è trovare valori vicini a 1. L'etichetta sull'asse X è la funzione che prevede l'etichetta dell'asse Y. Se una funzione ne prevede un'altra, è possibile rimuovere la funzione prevista (la funzione sull'asse Y). Nel nostro esempio, fare prevede  pclass , sibsp , parch , e embarked_Q . Dovremmo essere in grado di mantenere la fare, rimuovere gli altri e ottenere prestazioni simili :     

```
>>> rfpimp.plot_dependence_heatmap(
...     rfpimp.feature_dependence_matrix(X_train),
...     value_fontsize=12,
...     label_fontsize=14,
...     figsize=(8, 8),sn
... )
>>> fig = plt.gcf()
>>> fig.savefig(
...     "images/mlpr_0801.png",
...     dpi=300,
...     bbox_inches="tight",
... )
```
![image](https://user-images.githubusercontent.com/18244055/232059512-0b6e17f8-550f-4796-a90c-cc93b200352f.png)
   
 
Figura 8-1 Mappa del calore di dipendenza. Pclass , sibsp , parch, e embarked_Q può essere previsto da Fare, in modo che possiamo eliminarli. 
Ecco il codice che mostra che otteniamo un punteggio simile se rimuoviamo queste colonne:

```
>>> cols_to_remove = [
...     "pclass",
...     "sibsp",
...     "parch",
...     "embarked_Q",
... ]
>>> rf3 = RandomForestClassifier(random_state=42)
>>> rf3.fit(
...     X_train[
...         [
...             c
...             for c in X_train.columns
...             if c not in cols_to_remove
...         ]
...     ],
...     y_train,
... )
>>> rf3.score(
...     X_test[
...         [
...             c
...             for c in X_train.columns
...             if c not in cols_to_remove
...         ]
...     ],
...     y_test,
... )
0.7684478371501272

>>> rf4 = RandomForestClassifier(random_state=42)
>>> rf4.fit(X_train, y_train)
>>> rf4.score(X_test, y_test)
0.7659033078880407
```

**2.Lasso Regression**
Se si utilizza la regressione lasso, è possibile impostare un parametro alpha che funge da parametro di regolarizzazione. Man mano che aumenti il valore, riduci il peso delle funzioni meno importanti. Qui usiamo il modello LassoLarsCV per iterare su vari valori di alfa e tenere traccia dei coefficienti delle caratteristiche (vedi Figura 8-2 ):    

```
>>> from sklearn import linear_model
>>> model = linear_model.LassoLarsCV(
...     cv=10, max_n_alphas=10
... ).fit(X_train, y_train)
>>> fig, ax = plt.subplots(figsize=(12, 8))
>>> cm = iter(
...     plt.get_cmap("tab20")(
...         np.linspace(0, 1, X.shape[1])
...     )
... )
>>> for i in range(X.shape[1]):
...     c = next(cm)
...     ax.plot(
...         model.alphas_,
...         model.coef_path_.T[:, i],
...         c=c,
...         alpha=0.8,
...         label=X.columns[i],
...     )
>>> ax.axvline(
...     model.alpha_,
...     linestyle="-",
...     c="k",
...     label="alphaCV",
... )
>>> plt.ylabel("Regression Coefficients")
>>> ax.legend(X.columns, bbox_to_anchor=(1, 1))
>>> plt.xlabel("alpha")
>>> plt.title(
...     "Regression Coefficients Progression for Lasso Paths"
... )
>>> fig.savefig(
...     "images/mlpr_0802.png",
...     dpi=300,
...     bbox_inches="tight",
... )
```
![image](https://user-images.githubusercontent.com/18244055/232059782-96903e00-b310-42a2-85f3-9b6872f3ec9a.png)
 
Figura 8-2 Coefficienti di funzionalità poiché l'alfa varia durante la regressione del lazo .  

**3.Recursive Feature Elimination**
L'eliminazione ricorsiva delle funzionalità rimuoverà le funzionalità più deboli, quindi si adatta a un modello (vedere la Figura 8-3 ). Lo fa passando un modello -learn di scikit con a .coef _ o  l’attributo feature_importances _ : 

```
>>> from yellowbrick.features import RFECV
>>> fig, ax = plt.subplots(figsize=(6, 4))
>>> rfe = RFECV(
...     ensemble.RandomForestClassifier(
...         n_estimators=100
...     ),
...     cv=5,
... )
>>> rfe.fit(X, y)

>>> rfe.rfe_estimator_.ranking_
array([1, 1, 2, 3, 1, 1, 5, 4])

>>> rfe.rfe_estimator_.n_features_
4

>>> rfe.rfe_estimator_.support_
array([ True,  True, False, False,  True,
        True, False, False])

>>> rfe.poof()
>>> fig.savefig("images/mlpr_0803.png", dpi=300)
```

![image](https://user-images.githubusercontent.com/18244055/232059964-e137b5c5-8585-41b6-9228-8167beab62fd.png)
 
Figura 8-3. Eliminazione di funzionalità ricorsive. 

Useremo l'eliminazione delle features ricorsive per trovare le 10 features più importanti. (In questo set di dati aggregati troviamo che abbiamo trapelato la colonna di sopravvivenza!)

```
>>> from sklearn.feature_selection import RFE
>>> model = ensemble.RandomForestClassifier(
...     n_estimators=100
... )
>>> rfe = RFE(model, 4)
>>> rfe.fit(X, y)
>>> agg_X.columns[rfe.support_]
Index(['pclass', 'age', 'fare', 'sex_male'], dtype='object')
```

**4.Mutual Information**
Sklearn fornisce test non parametrici che useranno il vicino k-più vicino per determinare le informazioni reciproche tra funzionalità e target. Le informazioni reciproche quantificano la quantità di informazioni acquisite osservando un'altra variabile. Il valore è zero o più. Se il valore è zero, non vi è alcuna relazione tra loro (vedere la Figura 8-4 ). Questo numero non è limitato e rappresenta il numero di bit condivisi tra la funzione e la target:  

```
>>> from sklearn import feature_selection

>>> mic = feature_selection.mutual_info_classif(
...     X, y
... )
>>> fig, ax = plt.subplots(figsize=(10, 8))
>>> (
...     pd.DataFrame(
...         {"feature": X.columns, "vimp": mic}
...     )
...     .set_index("feature")
...     .plot.barh(ax=ax)
... )
>>> fig.savefig("images/mlpr_0804.png")
```
 
![image](https://user-images.githubusercontent.com/18244055/232060450-6beab1c9-8939-4400-a8bb-9dabeea3d7ee.png)
 
Figura 8-4. Trama di informazioni reciproche. 

**5.Analisi del componente principale**
Un'altra opzione per la selezione delle features è eseguire l'analisi dei componenti principali. Una volta che hai i principali componenti principali, esamina le features che contribuiscono maggiormente a loro. Queste sono features che hanno una maggiore varianza. Si noti che questo è un algoritmo senza supervisione e non tiene conto di y .Vedi “PCA” per maggiori dettagli.  

**RIDUZIONE DELLA DIMENSIONALITÀ**

Abbiamo coperto la PCA nel Capitolo 3, Sfide di interpretazione, ma non abbiamo estratto la varianza spiegata da essa, e l'abbiamo effettivamente usata per ridurre le dimensioni. Come si vede nel codice seguente, questa volta manterremo il numero di componenti (n_components) come numero di caratteristiche, e sfrutteremo la sua capacità di decomporre la varianza attraverso la decomposizione del valore singolare (SVD):

```
import math
import pandas as pd 
import numpy as np 
from sklearn.model_selection import train_test_split 
# Wrapper Methods
from mlxtend.feature_selection import SequentialFeatureSelector
# Models
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_selection import RFECV
from sklearn.decomposition import PCA

def pca(miss_imputation, las):
    # partiamo dalle colonne selezionate dai diversi metodi
    listavariabilolselezionate = las.rdd.map(lambda row : row[0]).collect()
    rand = 9 
    df =miss_imputation.select(listavariabilolselezionate + ['target']).toPandas()
    # lo faccio su un sample altrimenti non finisce più o si stacca environment
    sample_size = 0.1
    sample_train_idx = np.random.choice(df.shape[0],math.ceil(df.shape[0]*sample_size), replace=False)
    df = df.iloc[sample_train_idx]
    y = df['target'] 
    X = df.drop(['target'], axis=1)
    # splitto train test e validation
    X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.15, random_state=rand)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train,test_size=0.2, random_state=rand)

    pca = PCA(n_components=X_train.shape[1])
    fitted_pca = pca.fit(X_train)

    pca_evrs = pd.DataFrame({'col':X_train.columns, 'evr':fitted_pca.explained_variance_ratio_}).\
                            sort_values(by='evr',ascending=False)
    pca_cols = pca_evrs.head(150).col.tolist()

    lista =  pca_cols
    lista = list(dict.fromkeys(lista)) # elimino variabili duplicate nella lista

    my_dict = {
        'variabili': lista
    }
    df = spark.createDataFrame(pd.DataFrame(my_dict))
    return df
```
Anche in questo caso avrai una lista di variabili da utilizzare


**6.Importanza delle features**
La maggior parte dei modelli di alberi fornisce l'accesso a attributo feature_importances _ dopo la formazione. Un'importanza maggiore indica in genere che si verifica un errore maggiore quando la funzione viene rimossa dal modello. Vedi i capitoli per i vari modelli di alberi per maggiori dettagli.  

**7.Permutazion Importance**
Hai due documneti vedili entrambi

**1.Permutation Importance with Multicollinear or Correlated Features**

https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html#sphx-glr-auto-examples-inspection-plot-permutation-importance-multicollinear-py
In questo esempio, calcoliamo l'importanza della permutazione sul set di dati sul cancro al seno del Wisconsin usando la permutation_importance. Il RandomForestClassifier può facilmente ottenere circa il 97% di accuratezza su un set di dati di test. Poiché questo set di dati contiene caratteristiche multicollineari, l'importanza della permutazione mostrerà che nessuna delle caratteristiche è importante. Un approccio alla gestione della multicollinearità consiste nell'eseguire clustering gerarchico sulle correlazioni dell'ordine di rank-order delle caratteristiche di Spearman, scegliendo una soglia e mantenendo una singola caratteristica per ogni cluster.
See also Permutation Importance vs Random Forest Feature Importance (MDI)

```
print(__doc__)
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from scipy.cluster import hierarchy

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
```

**Random Forest Feature Importance on Breast Cancer Data**

In primo luogo, addestriamo una foresta casuale sul set di dati sul cancro al seno e ne valutiamo l'accuratezza su un set di test:

```
data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)
print("Accuracy on test data: {:.2f}".format(clf.score(X_test, y_test)))
```

**Accuracy on test data: 0.97**

Successivamente, tracciamo l'importanza delle caratteristiche basate sugli alberi e l'importanza della permutazione. Il grafico dell'importanza della permutazione mostra che il permuting di una caratteristica diminuisce l'accuratezza al massimo di 0,012, il che suggerisce che nessuna delle caratteristiche è importante. Questo è in contraddizione con l'alta precisione del test calcolato sopra: alcune caratteristiche devono essere importanti. L'importanza della permutazione è calcolata sul set di allenamento per mostrare quanto il modello si basa su ogni caratteristica durante l'allenamento.

```
result = permutation_importance(clf, X_train, y_train, n_repeats=10,
                                random_state=42)
perm_sorted_idx = result.importances_mean.argsort()

tree_importance_sorted_idx = np.argsort(clf.feature_importances_)
tree_indices = np.arange(0, len(clf.feature_importances_)) + 0.5

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8))
ax1.barh(tree_indices,
         clf.feature_importances_[tree_importance_sorted_idx], height=0.7)
ax1.set_yticklabels(data.feature_names)
ax1.set_yticks(tree_indices)
ax1.set_ylim((0, len(clf.feature_importances_)))
ax2.boxplot(result.importances[perm_sorted_idx].T, vert=False,
            labels=data.feature_names)
fig.tight_layout()
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/232061041-dd086799-dc24-46b6-912f-5ee4431fd577.png)
 

**Handling Multicollinear Features**
Quando le caratteristiche sono collineari, la permutating una caratteristica avrà uno scarso effetto sulle prestazioni dei modelli perché può ottenere le stesse informazioni da una caratteristica correlata. Un modo per gestire le caratteristiche multicollineari è quello di eseguire clustering gerarchico sulle correlazioni dell'ordine di rank-order di Spearman, selezionando una soglia e mantenendo una singola caratteristica da ogni cluster. In primo luogo, tracciamo una mappa termica delle caratteristiche correlate:

```
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8))
corr = spearmanr(X).correlation
corr_linkage = hierarchy.ward(corr)
dendro = hierarchy.dendrogram(corr_linkage, labels=data.feature_names, ax=ax1,
                              leaf_rotation=90)
dendro_idx = np.arange(0, len(dendro['ivl']))

ax2.imshow(corr[dendro['leaves'], :][:, dendro['leaves']])
ax2.set_xticks(dendro_idx)
ax2.set_yticks(dendro_idx)
ax2.set_xticklabels(dendro['ivl'], rotation='vertical')
ax2.set_yticklabels(dendro['ivl'])
fig.tight_layout()
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/232061143-07ec8428-aab8-44b9-acd9-bd07f44dc731.png)
 

Successivamente, selezioniamo manualmente una soglia tramite ispezione visiva del dendrogram per raggruppare le nostre caratteristiche in cluster e scegliere una caratteristica da mantenere da ogni cluster, selezionare quelle caratteristiche dal nostro dataset, e addestrare una nuova foresta casuale. L'accuratezza della prova della nuova foresta casuale non è cambiata molto rispetto alla foresta casuale addestrata sul set di dati completo.

```
cluster_ids = hierarchy.fcluster(corr_linkage, 1, criterion='distance')
cluster_id_to_feature_ids = defaultdict(list)
for idx, cluster_id in enumerate(cluster_ids):
    cluster_id_to_feature_ids[cluster_id].append(idx)
selected_features = [v[0] for v in cluster_id_to_feature_ids.values()]

X_train_sel = X_train[:, selected_features]
X_test_sel = X_test[:, selected_features]

clf_sel = RandomForestClassifier(n_estimators=100, random_state=42)
clf_sel.fit(X_train_sel, y_train)
print("Accuracy on test data with features removed: {:.2f}".format(
      clf_sel.score(X_test_sel, y_test)))
```

**Accuracy on test data with features removed: 0.97

Tree’s Feature Importance from Mean Decrease in Impurity (MDI)

L'importanza delle features basate sull'impurità classifica le caratteristiche numeriche come le caratteristiche più importanti. Come risultato, la variabile non predittiva random_num è classificata come la più importante!
Questo problema deriva da due limitazioni delle importazioni di caratteristiche basate sulle impurità:
* l’importanza  basate sull'impurità sono orientate verso caratteristiche di cardinalità elevata;
* l’inmportanza basate sulle impurità sono calcolate in base alle statistiche dei set di formazione e quindi non riflettono la capacità delle caratteristiche di essere utili per fare previsioni che generalizzano al set di prova (quando il modello ha sufficiente capacità).

![image](https://user-images.githubusercontent.com/18244055/232061462-30b6bb4c-91e6-481c-9ec3-3cbe9c8fb638.png)
 
In alternativa, le importazioni di permutazione di rf sono calcolate su un set di test. Questo mostra che la caratteristica di bassa cardinalità categorica, il sesso, è la caratteristica più importante.
Si noti anche che entrambe le caratteristiche casuali hanno importanze molto basse (vicine a 0) come previsto.

```
result = permutation_importance(rf, X_test, y_test, n_repeats=10,
                                random_state=42, n_jobs=2)
sorted_idx = result.importances_mean.argsort()

fig, ax = plt.subplots()
ax.boxplot(result.importances[sorted_idx].T,
           vert=False, labels=X_test.columns[sorted_idx])
ax.set_title("Permutation Importances (test set)")
fig.tight_layout()
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/232061575-feb64d88-c714-4ae5-acaf-0ba3944d364a.png)

 
E' anche possibile calcolare le importazioni di permutazione sul set di formazione. Questo rivela che random_num ottiene una classifica di importanza significativamente più alta rispetto a quella calcolata sul set di test. La differenza tra questi due grafici è una conferma che il modello RF ha una capacità sufficiente per utilizzare quella features numerica casuale da overfittare. È possibile confermare ulteriormente questo fatto eseguendo nuovamente questo esempio con RF vincolata con min_samples_leaf=10.

```
result = permutation_importance(rf, X_train, y_train, n_repeats=10,
                                random_state=42, n_jobs=2)
sorted_idx = result.importances_mean.argsort()

fig, ax = plt.subplots()
ax.boxplot(result.importances[sorted_idx].T,
           vert=False, labels=X_train.columns[sorted_idx])
ax.set_title("Permutation Importances (train set)")
fig.tight_layout()
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/232061649-43747f0a-069e-46a3-9b3f-e72998725d8e.png)
 

**2.Permutation Importance**

L'importanza della caratteristica di permutazione è definita come la diminuzione di un punteggio del modello quando un singolo valore di caratteristica viene mischiato casualmente [2]. Questa tecnica misura la differenza nelle prestazioni se permuti o mescoli un vettore di caratteristiche. L'idea chiave è che una funzione è importante, se le prestazioni del modello diminuiscono se tale funzione viene mescolata.
I vantaggi di questa tecnica sono:
* È molto intuitivo. Qual è il calo delle prestazioni se le informazioni in una funzione vengono distrutte mescolandole?
* Modello agnostico. Anche se inizialmente il metodo è stato sviluppato per Random Forest da Brieman, è stato presto adattato a un modello agnostico
* Nel modo in cui viene calcolato, tiene automaticamente conto di tutte le interazioni nel modello. Se le informazioni in una funzione vengono distrutte, vengono distrutte anche tutte le sue interazioni
* Non è necessario riqualificare il modello e quindi risparmiamo sul calcolo

ALGORITMO
* Calcola un punteggio di base utilizzando la metrica, il modello addestrato, la matrice delle caratteristiche e il vettore target
* Per ogni funzione nella matrice delle caratteristiche, crea una copia della matrice delle caratteristiche.
* Mescola la colonna della funzione, passala attraverso il modello addestrato per ottenere una previsione e utilizza la metrica per calcolare le prestazioni.
* Importanza = baseline - Punteggio
* Ripetere l'operazione per N volte per la stabilità statistica e assumere un'importanza media durante le prove.
IMPLEMENTATION
L'importanza della permutazione è implementata in almeno tre librerie in python: ELI5, mlxtend e in un ramo di sviluppo di Sci-kit Learn. Ho scelto la versione di mlxtend per nessun altro motivo se non la convenienza. Secondo Strobl et al. [3], "l'importanza grezza della [permutazione] ... ha proprietà statistiche migliori". al contrario di normalizzare i valori di importanza dividendo per la deviazione standard. Ho controllato il codice sorgente per mlxtend e Sci-kit Learn e non li normalizzano.

```
from mlxtend.evaluate import feature_importance_permutation
#This takes sometime. You can reduce this number to make the process faster
num_rounds = 50
imp_vals, all_trials = feature_importance_permutation(
    predict_method=rf.predict, 
    X=X_test.values,
    y=y_test.values,
    metric='accuracy',
    num_rounds=num_rounds, 
    seed=1)
permutation_importance = pd.DataFrame({'features': X_train.columns.tolist(), "permutation_importance": imp_vals}).sort_values('permutation_importance', ascending=False)
permutation_importance = permutation_importance.head(25)
permutation_importance.iplot(kind='bar',
               y='permutation_importance',
               x='features',
               yTitle='Permutation Importance',
               xTitle='Features',
               title='Permutation Importances',
              )
```
![image](https://user-images.githubusercontent.com/18244055/232062898-6a523307-00b3-47f1-b303-a96589b18ecd.png)
 
Tracciamo anche un diagramma a scatole di tutte le prove per avere un'idea della deviazione.
```
all_feat_imp_df = pd.DataFrame(data=np.transpose(all_trials),
                               columns=X_train.columns, index = range(0,num_rounds))
order_column = all_feat_imp_df.mean(axis=0).sort_values(ascending=False).index.tolist()
 
all_feat_imp_df[order_column[:25]].iplot(kind='box', xTitle = 'Features', yTitle='Permutation Importance')

```
 
INTERPRETATION
* I primi 4 rimangono gli stessi, ma i primi tre (stato civile, istruzione, età) sono molto più pronunciati nell'importanza della permutazione
* fnlwgt e random non arrivano nemmeno tra i primi 25
* Essere un Manager Exec o una Prof-specialità ha molto a che fare con se stai guadagnando> 50.000 o meno
* Tutto sommato, risuona con il nostro modello mentale del processo
* Tutto è hunky-dory nella terra di importanza caratteristica? Abbiamo il modo migliore di spiegare quali funzionalità utilizza il modello per le previsioni?

Sappiamo dalla vita che nulla è perfetto e nemmeno questa tecnica. Il tallone d'Achille è una correlazione tra le caratteristiche. Proprio come l'importanza della colonna drop, questa tecnica è influenzata anche dall'effetto della correlazione tra le funzionalità. Strobl et al. in Importanza variabile condizionale per foreste casuali [3] ha mostrato che "l'importanza della permutazione sopravvaluta l'importanza delle variabili predittive correlate". Soprattutto nell'insieme di alberi, se si hanno due variabili correlate, alcuni degli alberi potrebbero avere la funzione di selezione A e altri potrebbero aver scelto la funzione B. E mentre si fa questa analisi, in assenza della funzione A, gli alberi che hanno scelto la funzione B funzionerebbe bene e manterrebbe alte le prestazioni e viceversa. Ciò comporterà che entrambe le caratteristiche correlate A e B avranno importanza gonfiata.
Un altro svantaggio della tecnica è che l'idea di base nella tecnica riguarda la permutazione di una caratteristica. Ma questa è essenzialmente una casualità che non è sotto il nostro controllo. E per questo motivo i risultati possono variare notevolmente. Non lo vediamo qui, ma se la trama della scatola mostra una grande variazione di importanza per una caratteristica durante le prove, sarò diffidente nella mia interpretazione.

 
![image](https://user-images.githubusercontent.com/18244055/232063199-f1fa52bc-fb1e-41f4-a5a7-566a8889f3df.png)


C'è ancora un altro svantaggio di questa tecnica, che secondo me è la più preoccupante. Giles Hooker et al. [6] afferma: "Quando le caratteristiche del set di addestramento mostrano una dipendenza statistica, i metodi di permutazione possono essere molto fuorvianti se applicati al modello originale".
Consideriamo l'occupazione e l'istruzione. Possiamo comprenderlo da due punti di vista:
Logico: se ci pensate, l'occupazione e l'istruzione hanno una dipendenza definitiva. Puoi ottenere alcuni lavori solo se hai un'educazione sufficiente e statisticamente puoi tracciare parallelismi tra di loro. Quindi, se stiamo permutando una di quelle colonne, creerebbe combinazioni di caratteristiche che non hanno senso. Una persona con l'istruzione al decimo posto e l'occupazione come specialista del Prof non ha molto senso, vero? Quindi, quando stiamo valutando il modello, stiamo valutando casi senza senso come questi che confondono la metrica che usiamo per valutare l'importanza della caratteristica.
Matematica: occupazione e istruzione hanno una forte dipendenza statistica (possiamo vederlo dal diagramma di correlazione sopra). Quindi, quando stiamo permutando una di queste caratteristiche, stiamo forzando il modello ad esplorare sottospazi invisibili nello spazio delle caratteristiche ad alta dimensione. E questo costringe il modello a estrapolare e questa estrapolazione è una fonte significativa di errore.
Giles Hooker et al. [6] suggerisce metodologie alternative che combinano i metodi LOOC e Permutazione, ma tutte le alternative sono computazionalmente più intense e non hanno una forte garanzia teorica di avere migliori proprietà statistiche.
CON CARATTERISTICHE CORRELATE
Dopo aver identificato le funzionalità altamente correlate, esistono due modi per gestire le funzionalità correlate.
* Raggruppare le variabili altamente correlate e valutare solo una caratteristica del gruppo come rappresentante del gruppo
* Quando permuti le colonne, permuta l'intero gruppo di funzioni in una prova.

SIDENOTE (TRAIN OR VALIDATION)
Durante la discussione dell'importanza della colonna drop e dell'importanza della permutazione, una domanda dovrebbe esserti venuta in mente. Abbiamo passato il test / validation set ai metodi per calcolare l'importanza. Perché non allenarli insieme?
Questa è un'area grigia nell'applicazione di alcuni di questi metodi. Non c'è giusto o sbagliato qui perché ci sono argomenti a favore e contro entrambi. In Interpretable Machine Learning, Christoph Molnar sostiene un caso sia per i train che per i set di validazione.Il caso dei dati di test / validazione è un gioco da ragazzi. Per lo stesso motivo per cui non giudichiamo un modello in base all'errore nel set di training, non possiamo giudicare l'importanza della funzionalità in termini di prestazioni sul set di training (soprattutto perché l'importanza è intrinsecamente legata all'errore).Il caso dei dati del treno è controintuitivo. Ma se ci pensate, vedrete che ciò che vogliamo misurare è come il modello sta usando le funzionalità. E quali dati migliori giudicarli se non la formazione su cui è stato formato il modello? Un altro aspetto banale è anche il fatto che il modello verrebbe addestrato su tutti i dati disponibili e, in uno scenario così ideale, non ci saranno dati di test o di validazione su cui verificare le prestazioni. In Interpretable Machine Learning [5], la sezione 5.5.2 discute a lungo questo problema e anche con un esempio sintetico di SVM sovradimensionato.Tutto dipende dal fatto che tu voglia sapere su quali funzionalità si basa il modello per fare previsioni o il potere predittivo di ciascuna caratteristica su dati invisibili. Per es. se si sta valutando l'importanza della funzione nel contesto della selezione della funzione, non utilizzare i dati di test in nessuna circostanza (lì si sta adattando in modo eccessivo la selezione della funzione per adattarla ai dati di test).


**8.Variance Inflation Factor (VIF)**
Variance inflation factor (VIF)è una tecnica per stimare la gravità della multicollinearità tra variabili indipendenti nel contesto di una regressione. Viene calcolato come il rapporto di tutte le varianze di un modello con più termini, diviso per la varianza di un modello con un solo termine.
L'implementazione è abbastanza semplice (per il codice completo scaricare il Quaderno Jupyter):
Per prima cosa, impostiamo una regressione, utilizzando la libreria Patsy per generare matrici di progetto per target e predittori:

```
import pandas as pd
import numpy as np
from patsy import dmatrices, dmatrix
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


data.rename(columns={'Gross pay': 'Gross_pay', 'Phi-h': 'Phi_h', 'Random 1': 'Random1', 'Random 2': 'Random2', 
                     'Gross pay transform': 'Gross_pay_transform'}, inplace = True)
data.head()
```
![image](https://user-images.githubusercontent.com/18244055/232063562-2007a5ce-d42b-4f9e-8cf9-81359f952ac5.png)
 
Regression
```
outcome, predictors = dmatrices("Production ~ Gross_pay +Phi_h +Position +Pressure +Random1 +Random2 +Gross_pay_transform", 
                                data, return_type='dataframe')
```

Variance Inflation Factor

```
vif = pd.DataFrame()
vif["VIF Factor"] = [variance_inflation_factor(predictors.values, i) for i in range(predictors.shape[1])]
vif["features"] = predictors.columns
vif.round(1)
```
![image](https://user-images.githubusercontent.com/18244055/232063750-999d1489-07da-46ca-a33a-54ac423dd52e.png)

 
Gross_pay e Gross_pay_transform hanno un elevato fattore di inflazione di varianza perché "spiegano" la stessa varianza all'interno di questo set di dati.
Per questo modello, il risultato suggerisce di rinunciare a gross Pay o Gross Pay Transform, altrimenti il rischio è quello di costruire un modello ad alta multicollinearità (cioè le previsioni sarebbero molto suscettibili a piccole fluttuazioni di rumore).
Ma quale dovremmo abbandonare? Mi è venuto in mente che una possibilità sarebbe quella di lasciarne cadere una a turno e ricalcolare i fattori VIF.
Eliminiamo Gross_pay e ripetiamo il tutto:
```
data_d1=data.drop(columns=['Gross_pay'])
data_d1.head()
```

```
outcome, predictors = dmatrices("Production ~ Gross_pay_transform +Phi_h +Position +Pressure +Random1 +Random2", 
                                data_d1, return_type='dataframe')
vif = pd.DataFrame()
vif["VIF Factor"] = [variance_inflation_factor(predictors.values, i) for i in range(predictors.shape[1])]
vif["features"] = predictors.columns

vif.round(1)
```
![image](https://user-images.githubusercontent.com/18244055/232063885-dbb3d7a0-2076-401e-88fd-33944ca40f84.png)
 

Come si è visto nella tabella II, dopo aver eliminato i trasferimenti lordi delle retribuzioni, tutti i fattori VIF sono al di sotto del valore limite di 5 (regola empirica suggerita in questo articolo e riferimento in esso). Vorrei fare l'osservazione aggiuntiva che, poiché i fattori per il Phi-h e la retribuzione lorda sono ora vicini, anche se al di sotto del valore di cut-off, ci può essere una certa (minore quantità di) collinearità tra le due variabili, il che è coerente da aspettarsi in quanto entrambe le variabili contengono alcune informazioni sull'altezza (una di retribuzione, una di porosità).
Vediamo qualcosa di simile quando si toglie la retribuzione lorda; infatti, anche i fattori per la trasformazione della retribuzione lorda e Phi-h nella Tabella III sono vicini, sì, ma più piccoli. Concluderei che il VIF è molto utile per evidenziare la multicollinearità, ma non risponde necessariamente alla domanda di quale caratteristica collinare dovrebbe essere eliminata.

**9.LDA**
Supervised data compression via linear discriminant analysis
LDA può essere utilizzato come tecnica per l'estrazione di feature per aumentare l'efficienza computazionale e ridurre il grado di overfitting dovuto alla maledizione della dimensionalità nei modelli non regolarizzati. Il concetto generale alla base di LDA è molto simile a PCA, ma mentre PCA tenta di trovare gli assi dei componenti ortogonali della massima varianza in un set di dati, l'obiettivo in LDA è trovare il sottospazio delle features che ottimizza la separabilità delle classi. Nelle sezioni seguenti, discuteremo in dettaglio le somiglianze tra LDA e PCA e vedremo passo dopo passo l'approccio LDA. 

**Si trova Capitolo 5 del libro Python Machine Learning da studiare**

**10.Mean Decrease in Impurity**
La riduzione media dell'importanza dell'impurità di una features viene calcolata misurando l'efficacia della feature nel ridurre l'incertezza "uncertainty"  (nella classificazione) o la varianza (nella regressore) durante la creazione di alberi decisionali all'interno di qualsiasi metodo di Albero decisionale (Foresta casuale, Gradient Boosting, etc.).
ALGORITHM
Durante la costruzione dell'albero, ogni volta che viene effettuata una divisione, teniamo traccia di quale caratteristica ha reso la divisione, quale era l'impurità di Gini prima e dopo e quanti campioni ha influenzatoAlla fine del processo di costruzione dell'albero, si calcola il guadagno totale nell'indice Gini attribuito a ciascuna caratteristicaE nel caso di una foresta casuale o di alberi potenziati a gradiente, calcoliamo la media di questo punteggio su tutti gli alberi dell'insieme.
IMPLEMENTATION
Sci-kit Learn implementa questo per impostazione predefinita nell'importanza delle funzionalità nei modelli basati su alberi. Quindi recuperarli e tracciare le 25 migliori funzionalità è molto semplice.
Rf è il nostro modello:

```
feat_imp = pd.DataFrame({'features': X_train.columns.tolist(), "mean_decrease_impurity": rf.feature_importances_}).sort_values('mean_decrease_impurity', ascending=False)
feat_imp = feat_imp.head(25)
feat_imp.iplot(kind='bar',
               y='mean_decrease_impurity',
               x='features',
               yTitle='Mean Decrease Impurity',
               xTitle='Features',
               title='Mean Decrease Impurity',
              )
```
![image](https://user-images.githubusercontent.com/18244055/232064160-b00af540-5ec7-4cc3-b7b0-76f297f6b7e6.png)

 
Possiamo anche recuperare e tracciare la diminuzione media dell'impurità di ciascun albero come box plot.
```
# get the feature importances from each tree and then visualize the
# distributions as boxplots
all_feat_imp_df = pd.DataFrame(data=[tree.feature_importances_ for tree in
                                     rf],
                               columns=X_train.columns)
order_column = all_feat_imp_df.mean(axis=0).sort_values(ascending=False).index.tolist()
 
 
all_feat_imp_df[order_column[:25]].iplot(kind='box', xTitle = 'Features', yTitle='Mean Decease Impurity')
```

![image](https://user-images.githubusercontent.com/18244055/232064273-a4ee1aea-84e4-427f-8497-f49cd7fb2614.png)

 
INTERPRETATION
Le 4 principali features sono lmarital status, education_num, age, and hours_worked. Questo ha perfettamente senso, poiché hanno molto a che fare con quanto guadagni ,Notate le due caratteristiche fnlwgt e random in là? Sono più importanti dell'occupazione di una persona?Un altro avvertimento qui è che stiamo osservando le funzionalità one-hot come funzioni separate e potrebbe avere qualche influenza sul perché le funzioni di occupazione sono classificate in modo più basso che casuale. Affrontare le funzionalità One-hot quando si considera l'importanza delle funzionalità è un altro argomento.Diamo un'occhiata a cosa sono fnlwgt e random.La descrizione del set di dati per fnlwgt è una descrizione lunga e contorta di come l'agenzia di censimento utilizza il campionamento per creare "conteggi ponderati" di qualsiasi specifica caratteristica socio-economica della popolazione. In breve, è un peso di campionamento e nulla a che fare con quanto guadagna una personaE random è proprio quello che dice il nome. Prima di adattare il modello, ho creato una colonna con numeri casuali e l'ho chiamata casual.Ora, sicuramente, questa funzionalità non può essere più importanti di altre funzionalità come occupazione, classe di lavoro, sesso, ecc. Se è così, allora qualcosa non va.


**Drop column importance a.k.a Leave One Co-variate Out (LOOC)**
Drop column importance è un altro modo intuitivo di considerare l'importanza della features. Come suggerisce il nome, è un modo per rimuovere in modo iterativo una funzione e calcolare le diverse prestazioni.
I vantaggi della tecnica sono:
* Fornisce un quadro abbastanza accurato del potere predittivo di ciascuna features
* Uno dei modi più intuitivi per considerare l'importanza delle features
* Modello agnostico. Può essere applicato a qualsiasi modello
* Nel modo in cui viene calcolato, tiene automaticamente conto di tutte le interazioni nel modello. Se le informazioni in una funzione vengono distrutte, vengono distrutte anche tutte le sue interazioni.

Utilizzare i parametri del modello addestrato e calcolare la metrica desiderata su un campione OOB. È possibile utilizzare la convalida incrociata per ottenere il punteggio. Questa è la tua linea di base.Ora, rilascia una colonna alla volta dal tuo set di allenamento e riqualifica il modello (con gli stessi parametri e lo stato casuale) e calcola il punteggio OOB.Importanza = punteggio OOB –Baseline.
Codice:

Aumentondo i cv esempio cv=50 faccio 50 fold.Per adesso ne ho messo solo 3 Fold.

Qui hai tutto:
https://www.kdnuggets.com/2019/12/interpretability-black-box-part-2.html

```
def dropcol_importances(rf, X_train, y_train, cv = 3):
    rf_ = clone(rf)
    rf_.random_state = 42
    baseline = cross_val_score(rf_, X_train, y_train, scoring='accuracy', cv=cv)
    imp = []
    for col in X_train.columns:
        X = X_train.drop(col, axis=1)
        rf_ = clone(rf)
        rf_.random_state = 42
        oob = cross_val_score(rf_, X, y_train, scoring='accuracy', cv=cv)
        imp.append(baseline - oob)
    imp = np.array(imp)
     
    importance = pd.DataFrame(
            imp, index=X_train.columns)
    importance.columns = ["cv_{}".format(i) for i in range(cv)]
    return importance
```

Ho messo come metrica di vautazione accuracy ma potevo utilizzare queste metriche:

![image](https://user-images.githubusercontent.com/18244055/232064632-e249e790-9978-4c74-99e1-b4bb5f0ff86f.png)

Facciamo una convalida incrociata di 50 volte per stimare il nostro punteggio OOB. (So che è eccessivo, ma manteniamolo per aumentare i campioni per il nostro diagramma a scatole) Come in precedenza, stiamo pianificando la riduzione media della precisione e il diagramma a scatole per comprendere la distribuzione attraverso le prove di convalida incrociata.

```
drop_col_imp = dropcol_importances(rf, X_train, y_train, cv=50)
drop_col_importance = pd.DataFrame({'features': X_train.columns.tolist(), "drop_col_importance": drop_col_imp.mean(axis=1).values}).sort_values('drop_col_importance', ascending=False)
drop_col_importance = drop_col_importance.head(25)
drop_col_importance.iplot(kind='bar',
               y='drop_col_importance',
               x='features',
               yTitle='Drop Column Importance',
               xTitle='Features',
               title='Drop Column Importances',
              )
 
all_feat_imp_df = drop_col_imp.T
order_column = all_feat_imp_df.mean(axis=0).sort_values(ascending=False).index.tolist()
 
all_feat_imp_df[order_column[:25]].iplot(kind='box', xTitle = 'Features', yTitle='Drop Column Importance')
```
![image](https://user-images.githubusercontent.com/18244055/232064763-4a04f69b-90f7-430b-b88a-c470f9ec87e5.png)
![image](https://user-images.githubusercontent.com/18244055/232065082-6d54ef27-28da-47b3-9652-c07a81112ea1.png)


INTERPRETATION
Le 4 principali funzionalità still marital status, education_num, age, and hours_worked.
fnlwgt viene spostato in basso nell'elenco e ora compare dopo alcune delle occupazioni con codifica a caldo.random occupa ancora un alto rango, posizionandosi subito dopo le ore lavorate
Come previsto, il fnlwgt era molto meno importante del fatto che siamo stati portati a credere dall'importanza della riduzione media nell'impurità. L'elevata posizione della variabile random mi ha lasciato un po 'perplesso e ho rieseguito il calcolo dell'importanza considerando tutte le funzionalità one-hot come una. cioè far cadere tutte le colonne di occupazione e controllare il potere predittivo dell'occupazione. Quando lo faccio, posso vedere un livello casuale e inferiore rispetto all'occupazione e alla classe di lavoro. A rischio di rendere il post più grande di quanto non sia già, lasciamo quell'indagine per un altro giorno.

Quindi, abbiamo la soluzione perfetta? I risultati sono allineati con la riduzione media dell'impurità, hanno un senso coerente e possono essere applicati a qualsiasi modello.

****Boruta-shap****

https://github.com/Ekeany/Boruta-Shap
Questa libreria al momento non è presente in Foundry,provala su apple:

__pip install BorutaShap

BorutaShap è un metodo di selezione delle caratteristiche del wrapper che combina l'algoritmo di selezione delle caratteristiche Boruta con i valori shapley. Questa combinazione ha dimostrato di superare il metodo di importanza della permutazione originale sia in termini di velocità che di qualità del sottoinsieme di funzionalità prodotto. Questo algoritmo non solo fornisce un sottoinsieme migliore di funzionalità, ma può anche fornire contemporaneamente le classifiche globali delle funzionalità più accurate e coerenti che possono essere utilizzate anche per l'inferenza del modello. A differenza del pacchetto R originale, che limita l'utente a un modello Random Forest, BorutaShap consente all'utente di scegliere qualsiasi studente Tree Based come modello base nel processo di selezione delle funzionalità.
Nonostante i miglioramenti del runtime di BorutaShap, SHAP TreeExplainer scala linearmente con il numero di osservazioni, rendendo il suo utilizzo ingombrante per set di dati di grandi dimensioni. Per combattere questo, BorutaShap include una procedura di campionamento che utilizza il più piccolo sottocampione possibile dei dati disponibili ad ogni iterazione dell'algoritmo. Trova questo campione confrontando le distribuzioni prodotte da una foresta di isolamento del campione e i dati utilizzando ks-test. Dagli esperimenti, questa procedura può ridurre il tempo di esecuzione fino all'80% creando comunque un'approssimazione valida dell'intero set di dati. Anche con questi miglioramenti, l'utente potrebbe comunque desiderare una soluzione più rapida, quindi BorutaShap ha incluso un'opzione per utilizzare la diminuzione media dell'impurità gini. Questa misura di importanza è indipendente dal set di dati delle dimensioni poiché utilizza la struttura dell'albero per calcolare una classifica globale delle funzionalità, rendendolo molto più veloce di SHAP in set di dati più grandi. Sebbene questa metrica restituisca sottoinsiemi di funzionalità in qualche modo comparabili, non è una misura affidabile dell'importanza delle funzionalità globali nonostante il suo ampio utilizzo. Pertanto, consiglierei di utilizzare la metrica SHAP quando possibile.

Utilizzo con LightGBM
```
import numpy as np
import pandas as pd
from numerapi import NumerAPI
import sklearn
import lightgbm
from BorutaShap import BorutaShap

napi = NumerAPI()

current_round = napi.get_current_round(tournament=8)

# load int8 version of the data
napi.download_dataset("numerai_training_data_int8.parquet", "numerai_training_data_int8.parquet")
df = pd.read_parquet('numerai_training_data_int8.parquet')

# create era integer column for convenience
df["erano"] = df.era.astype(int)
eras = df.erano

# create model to be used by BorutaShap feature selector
# changes to the model choice affect the features that are chosen so there's lot's of room to experiment here
model = lightgbm.LGBMRegressor(n_jobs=-1, colsample_bytree=0.1, learning_rate=0.01, n_estimators=2000, max_depth=5)

# initialize the feature selector
Feature_Selector = BorutaShap(model=model,
                                    importance_measure='shap',
                                    classification=False)

# here I iterate over the 4 non-overlapping sets of eras and perform feature selection in each, then take the union of the selected features
# I'm just using standard 'target' for now, but it would be interesting to investigate other targets as well
# It may also be useful to look at the borderline features that aren't accepted or eliminated
good_features = []
for i in range(1,5):
    df_tmp = df[eras.isin(np.arange(i, 575, 4))]
    eras_tmp = eras[eras.isin(np.arange(i, 575, 4))]
    Feature_Selector.fit(X=df_tmp.filter(like='feature'), y=df_tmp['target'], groups=eras_tmp, n_trials=50, sample=False, train_or_test = 'test', normalize=True, verbose=True)
    good_features+=Feature_Selector.accepted
good_features = list(set(good_features))
```

Esempio Classificazione

```
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from lightgbm import *
from shaphypetune import BoostSearch, BoostBoruta, BoostRFE

import warnings
warnings.simplefilter('ignore')
```
```
### READ DATA ###

df = pd.read_csv("Churn Modeling.csv", index_col='RowNumber')
df.drop(['Surname'], axis=1, inplace=True)

print(df.shape)
df.head()
```

![image](https://user-images.githubusercontent.com/18244055/232065569-5dea6c0c-f568-46e9-abc6-08937bb77315.png)

Prima di iniziare, convertiamo le variabili categoriche in tipo category e aggiungiamo al set di dati alcune colonne casuali composte da semplice rumore. Facciamo questo per capire come il nostro modello calcola l'importanza della caratteristica. Iniziamo ad adattare e mettere a punto il nostro gradient boosting (LGBM). Ripetiamo il processo diverse volte con vari semi di divisione per ignorare la casualità nella selezione dei dati. L'importanza media delle caratteristiche è fornita di seguito:

```
cat_cols = list(df.head().select_dtypes(object).columns)
df[cat_cols] = df[cat_cols].astype("category")

np.random.seed(123)

for c in range(1,6):
    df[f"RANDOM_{c}"] = np.random.normal(0,5, (df.shape[0],1))
```

Adesso applichiamo shap e facciamo anche un gread_search

```
param_grid = {
    'n_estimators': 200,
    'learning_rate': [0.3, 0.2, 0.1],
    'num_leaves': [20, 25, 30]
}
def AUC(y_true, y_hat):
    return 'auc', roc_auc_score(y_true, y_hat), True

lgbm = LGBMClassifier(random_state=0, n_jobs=-1)

n_trials = 10
importances = np.zeros((df.shape[1]-1,))

for i in range(n_trials):
    
    print("----- TRIAL {} -----".format(i+1))

    X_train, X_test, y_train, y_test = train_test_split(
        df.drop(['Exited'], axis=1), df['Exited'], test_size=0.5, shuffle=True, random_state=i)

    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train, y_train, test_size=0.2, shuffle=True, random_state=i)

    model = BoostSearch(lgbm, param_grid=param_grid, greater_is_better=True, verbose=0)
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric=AUC, early_stopping_rounds=4, verbose=0)
    
    importances += model.estimator_.feature_importances_
    
importances /= n_trials
```

Plottiamo la feature importance:

```
imp_id = np.argsort(importances)

plt.figure(figsize=(8,6))
plt.barh(range(len(importances)), importances[imp_id], 
         color=['red' if 'RANDOM' in c else 'blue' for c in X_train.columns[imp_id]])
plt.yticks(range(len(importances)), X_train.columns[imp_id])
plt.xlabel('importance')
plt.show()
```

![image](https://user-images.githubusercontent.com/18244055/231774386-3c7f6147-29af-4a79-b87f-28aacf48b50b.png)

 
Sorprendentemente le caratteristiche casuali sono molto importanti per il nostro modello. Un altro presupposto sbagliato consiste nel considerare CustomerId un utile predittore. Questo è un identificatore univoco dei clienti che è erroneamente considerato importante dall'aumento del gradiente.
Fatte queste premesse, proviamo alcune tecniche di selezione delle caratteristiche sui nostri dati. Iniziamo con RFE. Combiniamo la messa a punto dei parametri con il processo di selezione delle caratteristiche. Come prima, ripetiamo l'intera procedura per diversi semi di divisione per mitigare la casualità nella selezione dei dati. Per ogni prova, memorizziamo le caratteristiche selezionate considerando le importanza delle caratteristiche standard basate su albero e le importanza SHAP. In questo modo possiamo tracciare quante volte una caratteristica viene selezionata al termine delle prove.
```
supports = np.zeros((df.shape[1]-1,))
for i in range(n_trials):
    
    print("----- TRIAL {} -----".format(i+1))

    X_train, X_valid, y_train, y_valid = train_test_split(
        df.drop(['Exited'], axis=1), df['Exited'], test_size=0.5, shuffle=True, random_state=i)

    model = BoostRFE(lgbm, min_features_to_select=1, step=1, param_grid=param_grid, greater_is_better=True, verbose=0)
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric=AUC, early_stopping_rounds=5, verbose=0)

    supports += model.support_.astype(int)

plt.figure(figsize=(8,6))
plt.barh(range(len(supports)), supports, 
         color=['red' if 'RANDOM' in c else 'blue' for c in X_train])
plt.yticks(range(len(supports)), X_train.columns); plt.xlabel('trials')
plt.title('how many times a feature is selected')
plt.show()
```

![image](https://user-images.githubusercontent.com/18244055/231774174-43889e6d-3444-4cad-94e1-aad50ca56a41.png)

 
Adesso BoostBoruta

```
supports = np.zeros((df.shape[1]-1,))
for i in range(n_trials):

    print("----- TRIAL {} -----".format(i+1))

    X_train, X_valid, y_train, y_valid = train_test_split(
        df.drop(['Exited'], axis=1), df['Exited'], test_size=0.5, shuffle=True, random_state=i)

    model = BoostBoruta(lgbm, perc=100, alpha=0.05, max_iter=100, param_grid=param_grid, greater_is_better=True, verbose=0)
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric=AUC, early_stopping_rounds=5, verbose=0)
    supports += model.support_.astype(int)

plt.figure(figsize=(8,6))
plt.barh(range(len(supports)), supports, 
         color=['red' if 'RANDOM' in c else 'blue' for c in X_train])
plt.yticks(range(len(supports)), X_train.columns); plt.xlabel('trials')
plt.title('how many times a feature is selected')
plt.show()
```
 
![image](https://user-images.githubusercontent.com/18244055/231774035-8acefd34-9a0e-41b6-9548-86450c7f99e4.png)


```
supports = np.zeros((df.shape[1]-1,))

for i in range(n_trials):
    
    print("----- TRIAL {} -----".format(i+1))

    X_train, X_valid, y_train, y_valid = train_test_split(
        df.drop(['Exited'], axis=1), df['Exited'], test_size=0.5, shuffle=True, random_state=i)

    model = BoostRFE(lgbm, min_features_to_select=1, step=1, param_grid=param_grid, greater_is_better=True,
                     importance_type='shap_importances', train_importance=False, verbose=0)
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric=AUC, early_stopping_rounds=5, verbose=0)

    supports += model.support_.astype(int)


plt.figure(figsize=(8,6))
plt.barh(range(len(supports)), supports, 
         color=['red' if 'RANDOM' in c else 'blue' for c in X_train])
plt.yticks(range(len(supports)), X_train.columns); plt.xlabel('trials')
plt.title('how many times a feature is selected')
plt.show()
```

![image](https://user-images.githubusercontent.com/18244055/231773886-7026eb45-ec90-4ffc-a217-3b8822582f49.png)

 
RFE con le importanza standard si rivela imprecisa nel nostro caso. Spesso seleziona i predittori casuali come rilevanti insieme a CustomerId. SHAP + RFE è decisamente meglio non selezionare le funzioni inutili ma concedendo allo stesso tempo alcune scelte sbagliate.


# Primo Run Modelli di Classificazione

Una prima cosa da fare è eseguire più tilogie di modelli come primo run per vedere quale modello funziona meglio

```
def many(complete_2019_distinct_df):
    from sklearn.model_selection import train_test_split
    import lightgbm as lgb
    import numpy as np
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    import lightgbm as lgb
    import shap
    import math
    import gc
    import matplotlib.pyplot as plt
    from sklearn import metrics, linear_model, tree, naive_bayes, neighbors, ensemble, \
        neural_network, svm, decomposition, manifold
    import lightgbm as lgb
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    import warnings

    from sklearn.metrics import roc_auc_score
    df = complete_2019_distinct_df.fillna(0)
    variabili_categoriche =[nome for nome, tipo in df.dtypes if tipo =='string']
    df = df.drop(*variabili_categoriche)
    df = get_schema2(df).drop('modello_di_riferimento','customer_key','dt_riferimento','privacy_profilazione')
    
    df = df.toPandas()
    schema = get_schema(df)
    df = df.astype(schema, copy=False)
    y = df['label']
    df = df.drop('label',axis=1)
    print(df.info())
    
    rand =9
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=42, stratify = y)

    params = {
        'boosting_type': 'gbdt',
        'objective': 'binary',
        'metric': 'auc',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': 0,
        'max_cat_to_onehot': 4,
        'lambda_l1': 1,
        'lambda_l2': 1,
        'seed': 100
    }

    class_models = {
       #Generalized Linear Models (GLMs)
        'logistic':{'model': linear_model.LogisticRegression()},
        'ridge':{'model': linear_model.RidgeClassifierCV(cv=5, alphas=[1e-3, 1e-2, 1e-1, 1], \
                                                        class_weight='balanced')},
        'lightGbm': {'model': lgb.LGBMClassifier(n_estimators=100).set_params(**params)},
        #Tree
        'decision_tree':{'model': tree.DecisionTreeClassifier(max_depth=7, random_state=rand)},
        'gradient_boosting':{'model':ensemble.GradientBoostingClassifier(n_estimators=210)},
        'random_forest':{'model':ensemble.RandomForestClassifier(max_depth=11, \
                                                                class_weight='balanced', random_state=rand)},
    }

    for model_name in class_models.keys():
        if model_name == 'lightGbm':
            fitted_model = class_models[model_name]['model'].fit(X_train, y_train,eval_set=(X_test, y_test), early_stopping_rounds=200)
            y_train_pred = fitted_model.predict(X_train.values)
        else:
            fitted_model = class_models[model_name]['model'].fit(X_train, y_train)
            y_train_pred = fitted_model.predict(X_train.values)
        if model_name == 'ridge':
            y_test_pred = fitted_model.predict(X_test.values)
        else:
            y_test_prob = fitted_model.predict_proba(X_test.values)[:,1]
            y_test_pred = np.where(y_test_prob > 0.5, 1, 0)
        class_models[model_name]['fitted'] = fitted_model
        class_models[model_name]['probs'] = y_test_prob
        class_models[model_name]['preds'] = y_test_pred
        class_models[model_name]['Accuracy_train'] = metrics.accuracy_score(y_train, y_train_pred)
        class_models[model_name]['Accuracy_test'] = metrics.accuracy_score(y_test, y_test_pred)
        class_models[model_name]['Recall_train'] = metrics.recall_score(y_train, y_train_pred)
        class_models[model_name]['Recall_test'] = metrics.recall_score(y_test, y_test_pred)
        if model_name != 'ridge':
            class_models[model_name]['ROC_AUC_test'] = metrics.roc_auc_score(y_test, y_test_prob)
        else:
            class_models[model_name]['ROC_AUC_test'] = 0
        class_models[model_name]['F1_test'] = metrics.f1_score(y_test, y_test_pred)
        class_models[model_name]['MCC_test'] = metrics.matthews_corrcoef(y_test, y_test_pred)
    class_metrics = pd.DataFrame.from_dict(class_models, 'index')[['Accuracy_train', 'Accuracy_test', \
                                                                'Recall_train', 'Recall_test', \
                                                                'ROC_AUC_test', 'F1_test', 'MCC_test']]

    print(class_metrics)

    return spark.createDataFrame(class_metrics.reset_index())
def get_schema(df):
    schema = df.dtypes.apply(lambda x: x.name).to_dict()
    dct2 = {}
    for c, t in schema.items():
        if t == 'object':
            dct2[c] = 'category'
        else:
            dct2[c] = t
    return dct2
def get_schema2(df):
    schema = {}
    for col in df.schema:
        schema[col.name] = col.dataType

    cols2 = []
    for c, t in schema.items():
        if str(t).startswith('Decimal'):
            cols2.append(F.col(c).cast('Double'))
        else:
            cols2.append(F.col(c))
    return df.select(cols2)
```
![image](https://user-images.githubusercontent.com/18244055/233326073-6df16b88-0a4e-42e8-8a15-1b0e812df3ed.png)

Come vaedi ROC_AUC_TEST più alto lo hanno LightGBM e Gradient_Boosting


# Modello di Classificazione di Base

Sia per Classificazione che per  Regressione ho trovato una Classe che fa tutto, può essere un buon modo per fare il primo modello di base 
Il git è qui: https://github.com/WillKoehrsen/feature-selector/blob/master/Feature%20Selector%20Usage.ipynb
La classe è questa: https://github.com/WillKoehrsen/feature-selector/blob/master/feature_selector/feature_selector.py

![image](https://user-images.githubusercontent.com/18244055/233334606-75f569a9-3124-4ff6-883c-e0c6c686470d.png)

Me la son salvata in classificazione

![image](https://user-images.githubusercontent.com/18244055/233334693-422031aa-056c-4049-b804-72fe50cb7f4d.png)


**Introduction: Feature Selector Usage**
In questo blocco note analizzeremo l'utilizzo della classe FeatureSelector per selezionare le funzionalità da rimuovere da un set di dati. Questa classe ha cinque metodi per trovare le funzioni da rimuovere:

* Trova le colonne con una frazione mancante maggiore di una soglia specificata
* Trova funzionalità con un solo valore univoco
* Trova le caratteristiche collineari identificate da un coefficiente di correlazione maggiore di un valore specificato
* Trova funzionalità con importanza 0,0 da una macchina per aumentare il gradiente
* Trova le funzioni che non contribuiscono a un'importanza cumulativa specificata della funzione dalla macchina per aumentare il gradiente
Il FeatureSelector è in lavorazione! Qualsiasi contributo su GitHub è apprezzato.

Sono Partito dal mio Car del modello compact

![image](https://user-images.githubusercontent.com/18244055/233351076-d94ecdae-7596-4659-be45-788b783c5a2f.png)

La prima cosa che faccio è eliminare le colonne con più di una certa soglia a missing e le variabili con un solo valore:

* identify_missing
* identify_single_unique


```
from sklearn.model_selection import train_test_split
import lightgbm as lgb
import numpy as np
import matplotlib.pyplot as plt 
   
df = df.drop('modello_di_riferimento','customer_key','dt_riferimento').toPandas()
    
train_labels = df_['label']
train = df_.drop('label', axis=1)

fs = FeatureSelector(data = train, labels = train_labels)
    
# Identify_missing
fs.identify_missing(missing_threshold=0.80)
missing_features = fs.ops['missing']
print(missing_features)

# Single Unique Value
fs.identify_single_unique()
single_unique = fs.ops['single_unique']
print(single_unique)

# escluso le variabili con più dell’80 percento di missing e con valori univoci    
df = df.drop(*list(dict.fromkeys(missing_features + single_unique )))
return df
```

Nel log ti dice quante variabili sono state escluse  per missing

![image](https://user-images.githubusercontent.com/18244055/233351717-c01d3137-de25-467f-acba-3a8c441b11ed.png)

Quante variabili per valori univoci

![image](https://user-images.githubusercontent.com/18244055/233352005-4e088a89-1a93-452d-9128-8753d2ad8b2b.png)

Con i due print vedi anche i nomi delle variabili.

**Importante :**
Ho dovuto crearmi una lista di dizionario

```
list(dict.fromkeys(missing_features + single_unique ))
```

perchè i dizionari non hanno valori doppi, una colonna può essere esclusa percheè ha più dell’80 percento di missing o perché a valori univoci
Inoltre ho modificato la classe e mi sono fatto restituire anche i grafici:

```
fs = FeatureSelector(data = train, labels = train_labels)
fig, ax = plt.subplots(nrows=1, ncols=2,figsize=(30,5))

# Identify_missing
fs.identify_missing(missing_threshold=0.8)
missing_features = fs.ops['missing']
print(missing_features)
fs.plot_missing(ax = ax[0])

fs.identify_single_unique()
single_unique = fs.ops['single_unique']
print(single_unique)
fs.plot_unique(ax = ax[1])   
fig.tight_layout()  
plt.show() 
```

![image](https://user-images.githubusercontent.com/18244055/233352539-3b5d620d-2c95-4f47-a506-f6821171c8cf.png)

Adesso escludo le variabili che hanno:
* identificare_zero_importance
* identificare_low_importance
Nel passaggio precedente ho eliminato le variabili con un numero di missing maggiore dell’80% e che hanno valori univoci .Adesso il numero di variabili rispetto al dataset iniziale si è ridotto ,all’inizio avevamo 869 variabili adesso sono 498.

Adesso elimino usando lightGBM lo trovi nella Classe il metodo:

```
# Iterate through each fold
for _ in range(n_iterations):

    if task == 'classification':
        model = lgb.LGBMClassifier(n_estimators=100, learning_rate = 0.05, verbose = -1)

    elif task == 'regression':
        model = lgb.LGBMRegressor(n_estimators=100, learning_rate = 0.05, verbose = -1)

    else:
        raise ValueError('Task must be either "classification" or "regression"')
```

come vedi fa una specie di cross-validation per selezionare le variabili meno importanti.

```
from sklearn.model_selection import train_test_split
import lightgbm as lgb
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.metrics import roc_auc_score
df = pre_last_v1

# Elimino per adesso le variabili categoriche le inserisco lo stesso nel modello 
# Anche perchè il metodo per le variabili categoriche mi fa il get_dummy
variabili_categoriche =[nome for nome, tipo in df.dtypes if tipo =='string']
df_ = df.drop(*variabili_categoriche).toPandas()
# Lo devi mettere lo get_schema altrimenti va in errore
schema = get_schema(df_)
df_ = df_.astype(schema, copy=False)

train_labels = df_['label']
train = df_.drop('label', axis=1)
'''
identify_zero_importance
identify_low_importance
'''
fs = FeatureSelector(data = train, labels = train_labels)

################################################################ #
#Zero Importance Features
################################################################ #
fs.identify_zero_importance(task = 'classification', eval_metric = 'auc', n_iterations = 10, early_stopping = 20)
zero_importance_features = fs.ops['zero_importance']
print(zero_importance_features)

################################################################ #
#Low Importance Features
################################################################ #
fs.identify_low_importance(cumulative_importance = 0.99)
low_importance_features = fs.ops['low_importance']
fs.plot_feature_importances(threshold = 0.99, plot_n = 12)
plt.show()
print(low_importance_features)

df = pre_last_v1.drop(*list(dict.fromkeys(zero_importance_features + low_importance_features)))
return df

def get_schema(df):
schema = df.dtypes.apply(lambda x: x.name).to_dict()
dct2 = {}
for c, t in schema.items():
    if t == 'object':
        dct2[c] = 'category'
    else:
        dct2[c] = t
return dct2
```

**Importante:** anche se le variabili categoriche le hai eliminate prima di usare il metodo devi usare comunque get_schema altrimenti ti va in errore.
Ho anche plottato il numero di feature che coprono il 99% dell’importanza,come vedi dal grafico sono un po’ di più di 300. 

![image](https://user-images.githubusercontent.com/18244055/233353442-4bb5d640-fc0f-4b88-afa8-a109062029b4.png)

Adesso anche se nel documento questa parte la mette prima dell’esclusione delle variabili con zero importanza e con poca importanza io la metto adesso ,è la parte:

* **identificare_collinear**

I due metodi precedenti mi hanno ridotto il numero delle variabili a 338.

```
from sklearn.model_selection import train_test_split
import lightgbm as lgb
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.metrics import roc_auc_score
df = pre.drop('hh_key')

#Elimino per adesso le variabili categoriche le inserisco lo stesso nel modello 
#Anche perchè il metodo per le variabili categoriche mi fa il get_dummy
variabili_categoriche =[nome for nome, tipo in df.dtypes if tipo =='string']
df_ = df.drop(*variabili_categoriche).toPandas()
#Lo devi mettere lo get_schema altrimenti va in errore
schema = get_schema(df_)
df_ = df_.astype(schema, copy=False)

train_labels = df_['label']
train = df_.drop('label', axis=1)
```

variabili correlate 

```
fs = FeatureSelector(data = train, labels = train_labels)
fs.identify_collinear(correlation_threshold=0.90)
correlated_features = fs.ops['collinear']
fs.plot_collinear()
plt.show()

df = pre.drop(*list(dict.fromkeys(correlated_features)))
return df
```

**Importante** : se due colonne sono collineari il metodo **rimuove è quella che arriva per ultima in termini di ordinamento delle colonne nel dataframe.Forse meglio il mio metodo dove elimina quelle meno importanti.Proviamo questo metodo:**
Mi ha plottato anche la matrice di correlazione:
 
![image](https://user-images.githubusercontent.com/18244055/233353795-70599918-c5b4-4a71-b910-c4e2089694a4.png)

Il metodo mi ha eliminato:

![image](https://user-images.githubusercontent.com/18244055/233353840-edb589b7-ac6f-4ac9-aaac-a5db3d8ae9f7.png)

Sono rimasto con 189 variabili .

Adesso utilizzo un modello semplice sul dataset finale:

```
from sklearn.model_selection import train_test_split
import lightgbm as lgb
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.metrics import roc_auc_score
df = get_schema2(pre_1).drop('hh_key')

df = df.toPandas()
schema = get_schema(df)
df = df.astype(schema, copy=False)
y = df['label']
df = df.drop('label',axis=1)

X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=42, stratify = y)

model = lgb.LGBMClassifier(n_estimators=100, learning_rate = 0.05,class_weight = 'balanced', verbose = -1)
model.fit(X_train, y_train,eval_set=[(X_train, y_train),(X_test, y_test)],early_stopping_rounds=20)
y_train_prob = model.predict_proba(X_train)[:, 1]
y_test_prob = model.predict_proba(X_test)[:, 1]
y_test_pred = model.predict(X_test)
y_train_pred = model.predict(X_train) 
plot_metric(model, y_test, y_test_prob, y_test_pred)
```


come vedi ho usato un modello LGBM con 100 alberi non di più e i parametri di default tranne **class_weight = 'balanced'**.Per fare i grafici di sintesi del modello ho usato la funzione plot_metric che trovi alla fine del documento:

![image](https://user-images.githubusercontent.com/18244055/233354050-59bb94ff-4c06-4f14-b907-d312d8b52549.png)
 
Come vedi il modello ha performato bene ho un AUC del 73,2 che è in linea con quelli che ho fatto sullo stesso dataset, in piu se vedi il grafico della log-loss non c’è overfitting.La logloss comunque se vedi è alta un po’ meno di 0.60.

![image](https://user-images.githubusercontent.com/18244055/233354090-d1661f5f-af7e-4109-bbc5-d8b4d1e8c915.png)

Se sullo stesso dataset uso un modello più complesso con più alberi e alcuni parametri:

```
from sklearn.model_selection import train_test_split
import lightgbm as lgb
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.metrics import roc_auc_score
df = get_schema2(pre_1)

df = df.toPandas()
schema = get_schema(df)
df = df.astype(schema, copy=False)
y = df['label']
df = df.drop('label',axis=1)

X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=42, stratify = y)

#specify your configurations as a dict
params = {
    'boosting_type': 'gbdt',
    'objective': 'binary',
    'class_weight' :'balanced', 
    'num_leaves': 31,
    'learning_rate': 0.05,
    'n_estimators' :10000,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': 0,
    'max_cat_to_onehot': 4,
    'lambda_l1': 1,
    'lambda_l2': 1,
    'seed': 100
}

model = lgb.LGBMClassifier()
model.set_params(**params) 
model.fit(X_train, y_train,eval_set=[(X_train, y_train),(X_test, y_test)],early_stopping_rounds=20)

y_train_prob = model.predict_proba(X_train)[:, 1]
y_test_prob = model.predict_proba(X_test)[:, 1]
y_test_pred = model.predict(X_test)
y_train_pred = model.predict(X_train) 

plot_metric(model, y_test, y_test_prob, y_test_pred)
```

![image](https://user-images.githubusercontent.com/18244055/233354187-98cc50e6-eca9-4bba-9502-146f6724c584.png)

 
In termini di AUC è peggiore e anche come matrice di confusione , è migliore solo come log-loss.E’ un modello più complesso ci ha messo tanto tempo a girare ma non ha migliorato le performance.Quindi quando si dice che per ridurre overfitting devi usare un modello non molto profondo in termini di numero di alberi è vero.
 
![image](https://user-images.githubusercontent.com/18244055/233356764-6c04332d-7a8b-4b46-8c65-53962b5f8e3f.png)

Inoltre mi salvo la label ,la prediction e la probabilità e mi creo grazie a questa funzione questi grafici:

```
y_train_prob = model.predict_proba(X_train)[:, 1]
y_test_prob = model.predict_proba(X_test)[:, 1]
y_test_pred = model.predict(X_test)
y_train_pred = model.predict(X_train) 
plot_metric(model, y_test, y_test_prob, y_test_pred)
import pandas as pd
df = y_test.to_frame()
df['prob'] = y_test_prob
df['predict'] = y_test_pred

return spark.createDataFrame(df)
```

Uso questa funzione:

```
def binary_performances(y_true, y_prob, thresh=0.5, labels=['Positives','Negatives']):
    
    import seaborn as sns
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, auc, roc_curve
    
    shape = y_prob.shape
    if len(shape) > 1:
        if shape[1] > 2:
            raise ValueError('A binary class problem is required')
        else:
            y_prob = y_prob[:,1]
    
    plt.figure(figsize=[15,4])
    
    #1 -- Confusion matrix
    cm = confusion_matrix(y_true, (y_prob>thresh).astype(int))
    
    plt.subplot(131)
    ax = sns.heatmap(cm, annot=True, cmap='Blues', cbar=False, 
                     annot_kws={"size": 14}, fmt='g')
    cmlabels = ['True Negatives', 'False Positives',
               'False Negatives', 'True Positives']
    for i,t in enumerate(ax.texts):
        t.set_text(t.get_text() + "\n" + cmlabels[i])
    plt.title('Confusion Matrix', size=15)
    plt.xlabel('Predicted Values', size=13)
    plt.ylabel('True Values', size=13)
      
    #2 -- Distributions of Predicted Probabilities of both classes
    plt.subplot(132)
    plt.hist(y_prob[y_true==1], density=True, bins=25,
             alpha=.5, color='green',  label=labels[0])
    plt.hist(y_prob[y_true==0], density=True, bins=25,
             alpha=.5, color='red', label=labels[1])
    plt.axvline(thresh, color='blue', linestyle='--', label='Boundary')
    plt.xlim([0,1])
    plt.title('Distributions of Predictions', size=15)
    plt.xlabel('Positive Probability (predicted)', size=13)
    plt.ylabel('Samples (normalized scale)', size=13)
    plt.legend(loc="upper right")
    
    #3 -- ROC curve with annotated decision point
    fp_rates, tp_rates, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fp_rates, tp_rates)
    plt.subplot(133)
    plt.plot(fp_rates, tp_rates, color='orange',
             lw=1, label='ROC curve (area = %0.3f)' % roc_auc)
    plt.plot([0, 1], [0, 1], lw=1, linestyle='--', color='grey')
    tn, fp, fn, tp = [i for i in cm.ravel()]
    plt.plot(fp/(fp+tn), tp/(tp+fn), 'bo', markersize=8, label='Decision Point')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', size=13)
    plt.ylabel('True Positive Rate', size=13)
    plt.title('ROC Curve', size=15)
    plt.legend(loc="lower right")
    plt.subplots_adjust(wspace=.3)
    plt.show()

    tn, fp, fn, tp = [i for i in cm.ravel()]
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    F1 = 2*(precision * recall) / (precision + recall)
    results = {
        "Precision": precision, "Recall": recall,
        "F1 Score": F1, "AUC": roc_auc
    }
    
    prints = [f"{kpi}: {round(score, 3)}" for kpi,score in results.items()]
    prints = ' | '.join(prints)
    print(prints)
    
    return results
```

La utilizzo prima per il modello semplice:

```
import matplotlib.pyplot as plt
ll = test.toPandas()
y_true = ll['label']
y_prob = ll['prob']
binary_performances(y_true, y_prob)
plt.show()
return None  
```

![image](https://user-images.githubusercontent.com/18244055/233356950-830dac41-93ff-46ff-b540-698e0307b1b6.png)

Adesso sul modello complesso:
 
![image](https://user-images.githubusercontent.com/18244055/233356994-2c42a39a-efac-42a0-8255-d97a8a47e959.png)

Anche da questo grafico si nota come il modello più semplice è migliore.

**Documento**
Questo set di dati è stato utilizzato come parte del concorso Home Credit Default Risk su Kaggle. È destinato a un'attività di classificazione dell'apprendimento automatico supervisionata in cui l'obiettivo è prevedere se un cliente sarà inadempiente su un prestito. L'intero set di dati può essere scaricato [qui] e lavoreremo con un piccolo campione di 10.000 righe.
Il selettore di funzionalità è stato progettato per essere utilizzato per attività di apprendimento automatico, ma può essere applicato a qualsiasi set di dati.\ I metodi basati sull'importanza delle funzionalità richiedono un problema di apprendimento automatico supervisionato.

```
train = pd.read_csv('data/credit_example.csv')
train_labels = train['TARGET']
train = train.drop(columns = ['TARGET'])
train.head()
```

**Implementation**

FeatureSelector ha cinque funzioni per identificare le colonne da rimuovere:

* **identify_missing**
* **identify_single_unique**
* **identificare_collinear**
* **identificare_zero_importance**
* **identificare_low_importance**

Questi metodi trovano le funzionalità da eliminare in base a criteri specificati. Le funzionalità identificate sono archiviate nell'attributo ops (un dizionario Python) di **FeatureSelector**. Possiamo rimuovere le funzionalità identificate manualmente o utilizzare la funzione di rimozione in **FeatureSelector** per rimuovere effettivamente le funzionalità.

**Create the Instance**
Il **FeatureSelector** richiede solo un set di dati con osservazioni nelle righe e caratteristiche nelle colonne (dati strutturati standard). Stiamo lavorando con un problema di machine learning classificato, quindi trasmettiamo anche le etichette di formazione.

```
fs = FeatureSelector(data = train, labels = train_labels)
```


**1. Missing Values**

Il primo metodo di selezione delle features è semplice: trova le colonne con una frazione mancante maggiore di una soglia specificata. Per questo esempio utilizzeremo una soglia di 0,6 che corrisponde alla ricerca di funzionalità con più del 60% di valori mancanti. (Questo metodo non codifica a caldo prima le funzionalità).

```
fs.identify_missing(missing_threshold=0.6)
```

È possibile accedere alle features identificate per la rimozione tramite il dizionario operativo dell'oggetto **FeatureSelector**.

```
missing_features = fs.ops['missing']
missing_features[:10]
```

Possiamo anche tracciare un istogramma della frazione di colonna mancante per tutte le colonne nel set di dati:

```
fs.plot_missing()
```

![image](https://user-images.githubusercontent.com/18244055/233357709-3e6c3133-066b-4824-9202-326996912c41.png)
 
Per informazioni dettagliate sulle frazioni mancanti, possiamo accedere all'attributo missing_stats, un dataframe delle frazioni mancanti per tutte le caratteristiche:

```
fs.missing_stats.head(10)
```
 
![image](https://user-images.githubusercontent.com/18244055/233357769-3ca23bcd-ba78-4665-9857-dfe73d4605b0.png)


**2. Single Unique Value**
Il metodo successivo è semplice: trova tutte le features che hanno un solo valore univoco. (Questo non codifica a caldo le funzionalità). 

```
fs.identify_single_unique()
single_unique = fs.ops['single_unique']
single_unique
```

Possiamo tracciare un istogramma del numero di valori univoci in ciascuna caratteristica del set di dati.

```
fs.plot_unique()
```

![image](https://user-images.githubusercontent.com/18244055/233357887-907e309f-cb7e-4b5f-8ed2-df8e1b739232.png)

Infine, possiamo accedere a un dataframe con il numero di valori univoci per caratteristica.

```
fs.unique_stats.sample(5)
```

![image](https://user-images.githubusercontent.com/18244055/233357982-e0e4b986-589c-483d-9416-fa4c152fcf32.png)


**3. Collinear (highly correlated) Features**
Questo metodo trova coppie di caratteristiche collineari in base al coefficiente di correlazione di Pearson. Per ogni coppia sopra la soglia specificata (in termini di valore assoluto), identifica una delle variabili da rimuovere. Abbiamo bisogno di passare in una correlazione_threshold.
Questo metodo si basa sul codice trovato su https://chrisalbon.com/machine_learning/feature_selection/drop_highly_correlated_features/
Per ogni coppia, la caratteristica che verrà rimossa è quella **che arriva per ultima in termini di ordinamento delle colonne nel dataframe.** (Questo metodo non codifica i dati in anticipo a meno che one_hot=True. Pertanto le correlazioni vengono calcolate solo tra colonne numeriche)

```
fs.identify_collinear(correlation_threshold=0.975)
correlated_features = fs.ops['collinear']
correlated_features[:5]
```

Possiamo visualizzare una mappa di calore delle correlazioni al di sopra della soglia. Le funzioni che verranno eliminate si trovano sull'asse x.

![image](https://user-images.githubusercontent.com/18244055/233358349-2e9d23c5-4ec8-475f-a2d8-a21b2f298121.png)

Per tracciare tutte le correlazioni nei dati, possiamo passare **plot_all = True** alla funzione **plot_collinear.**

```
fs.plot_collinear(plot_all=True)
```

![image](https://user-images.githubusercontent.com/18244055/233358506-6aaa51c4-decc-4e8d-9ae5-05e6176758ba.png)
 
```
fs.identify_collinear(correlation_threshold=0.98)
fs.plot_collinear()
```

![image](https://user-images.githubusercontent.com/18244055/233358550-adf902d3-343f-4d13-9224-1694e6ed0834.png)

 
Per visualizzare i dettagli delle correlazioni sopra la soglia, accediamo all'attributo record_collinear che è un dataframe. La funzione drop_feature verrà rimossa e per ogni funzione che verrà rimossa, potrebbero esserci diverse correlazioni con la funzione corr_feature che sono al di sopra della correlation_threshold..

```
fs.record_collinear.head()
```

![image](https://user-images.githubusercontent.com/18244055/233358623-6b94d301-af8d-445a-a8bf-807caecd9fba.png)

**4. Zero Importance Features**
Questo metodo si basa su un modello di apprendimento automatico per identificare le funzionalità da rimuovere. Richiede quindi un problema di apprendimento supervisionato con etichette. Il metodo funziona trovando l'importanza delle funzionalità utilizzando una macchina per aumentare il gradiente implementata nella libreria LightGBM.
Per ridurre la varianza nell'importanza delle caratteristiche calcolate, il modello viene addestrato per impostazione predefinita 10 volte. Il modello è anche addestrato per impostazione predefinita con arresto anticipato utilizzando un set di convalida (15% dei dati di addestramento) per identificare il numero ottimale di stimatori da addestrare. I seguenti parametri possono essere passati al metodo identity_zero_importance:
* **task: classification** o **regression**. La metrica e le etichette devono corrispondere all'attività
* **eval_metric**: la metrica utilizzata per l'arresto anticipato (ad esempio **auc** per la classificazione o **l2** per la regressione). Per visualizzare un elenco delle metriche disponibili, fare riferimento ai documenti di LightGBM
* **n_iterazions**: numero di esecuzioni di addestramento. L'importanza delle funzioni viene calcolata in media durante le sessioni di allenamento (**default = 10**)
* **early_stopping**: se utilizzare l'arresto anticipato durante il training del modello (default = True). L'arresto anticipato interrompe l'addestramento degli stimatori (alberi decisionali) quando le prestazioni su un set di convalida non diminuiscono più per un numero specificato di stimatori (100 per impostazione predefinita in questa implementazione). L'arresto anticipato è una forma di regolarizzazione utilizzata per prevenire l'overfitting dei dati di allenamento.

I dati vengono prima codificati a caldo per l'uso nel modello. Ciò significa che alcune delle funzionalità di importanza zero possono essere create dalla codifica one-hot. Per visualizzare le colonne codificate one-hot, possiamo accedere a **one_hot_features** di FeatureSelector.Nota di cautela: contrariamente agli altri metodi, le caratteristiche importanti di un modello non sono deterministiche (hanno un po' di casualità). I risultati dell'esecuzione di questo metodo possono cambiare ogni volta che viene eseguito.

```
fs.identify_zero_importance(task = 'classification', eval_metric = 'auc', 
                            n_iterations = 10, early_stopping = True)
```


L'esecuzione del modello di aumento del gradiente richiede una codifica a caldo delle funzionalità. Queste funzionalità vengono salvate nell'attributo one_hot_features di FeatureSelector. Le caratteristiche originali vengono salvate in base_features.

```
one_hot_features = fs.one_hot_features
base_features = fs.base_features
print('There are %d original features' % len(base_features))
print('There are %d one-hot features' % len(one_hot_features))
```

L'attributo data di FeatureSelector contiene il dataframe originale. Dopo la codifica one-hot, l'attributo data_all contiene i dati originali più le funzionalità codificate one-hot.

```
fs.data_all.head(10)
```

 
![image](https://user-images.githubusercontent.com/18244055/233359489-3d4c0af7-1ea4-4f92-98c1-2964cb48baae.png)

```
zero_importance_features = fs.ops['zero_importance']
zero_importance_features[10:15]
```

**Plot Feature Importances**
Il grafico dell'importanza delle caratteristiche che utilizza **plot_feature_importances** ci mostrerà le caratteristiche più importanti di **plot_n** (su una scala normalizzata in cui le caratteristiche si sommano a 1). Ci mostra anche l'importanza cumulativa delle funzioni rispetto al numero di funzioni.
Quando tracciamo l'importanza delle caratteristiche, possiamo passare in una soglia che identifica il numero di caratteristiche necessarie per raggiungere un'importanza cumulativa specificata. Ad esempio, soglia = 0,99 ci dirà il numero di funzioni necessarie per rappresentare il 99% dell'importanza totale.

```
fs.plot_feature_importances(threshold = 0.99, plot_n = 12)
```

![image](https://user-images.githubusercontent.com/18244055/233359919-b13c8a5c-4349-4bfa-8604-508aa978c583.png)

![image](https://user-images.githubusercontent.com/18244055/233359950-127fc95b-1045-4849-9412-233427bfe690.png)

**5. Low Importance Features**
Questo metodo si basa sull'importanza delle features dalla macchina per aumentare il gradiente (**identify_zero_importance** deve essere eseguito prima) trovando le funzionalità di importanza più bassa non necessarie per raggiungere un'importanza totale cumulativa specificata. Ad esempio, se passiamo a 0,99, questo troverà le caratteristiche più importanti che non sono necessarie per raggiungere il 99% dell'importanza della caratteristica totale.
Quando si utilizza questo metodo, è necessario aver già eseguito identify_zero_importance e è necessario passare un'importanza_cumulativa che rappresenti quella frazione dell'importanza totale della funzionalità.
Nota di cautela: questo metodo si basa sul modello di aumento del gradiente presenta importanti e anche in questo caso non è deterministico. Consiglio di eseguire questi due metodi più volte con parametri variabili e testare ogni set di funzionalità risultante piuttosto che selezionare un numero e attenersi ad esso.

```
fs.identify_low_importance(cumulative_importance = 0.99)
```

Le caratteristiche di bassa importanza da rimuovere sono quelle che non contribuiscono all'importanza cumulativa specificata. Questi sono disponibili anche nel dizionario delle operazioni.

```
low_importance_features = fs.ops['low_importance']
low_importance_features[:5]
```

**Removing Features**

Dopo aver identificato le funzionalità da rimuovere, abbiamo diversi modi per eliminare le funzionalità. Possiamo accedere a qualsiasi elenco di funzionalità nel dizionario Removal_ops e rimuovere le colonne manualmente. Possiamo anche utilizzare il metodo remove, passando i metodi che hanno identificato le funzionalità che vogliamo rimuovere.
Questo metodo restituisce i dati risultanti che possiamo quindi utilizzare per l'apprendimento automatico. I dati originali saranno ancora accessibili nell'attributo dati del Selettore funzionalità.
Fai attenzione ai metodi utilizzati per rimuovere le funzionalità! È una buona idea controllare le funzionalità che verranno rimosse prima di utilizzare la funzione di rimozione.

```
train_no_missing = fs.remove(methods = ['missing'])
train_no_missing_zero = fs.remove(methods = ['missing', 'zero_importance'])
```

Per rimuovere le funzionalità da tutti i metodi, passare method='all'. Prima di farlo, possiamo controllare quante funzioni verranno rimosse usando check_removal. Questo restituisce un elenco di tutte le funzionalità che sono state identificate per la rimozione.

```
train_removed = fs.remove(methods = 'all')
```

Ora possiamo rimuovere tutte le funzionalità identificate.

**Handling One-Hot Features**
Se osserviamo il dataframe restituito, potremmo notare diverse nuove colonne che non erano nei dati originali. Questi vengono creati quando i dati sono codificati a caldo per l'apprendimento automatico. Per rimuovere tutte le funzionalità one-hot, possiamo passare **keep_one_hot = False** al metodo **remove**.

```
train_removed_all = fs.remove(methods = 'all', keep_one_hot=False)
print('Original Number of Features', train.shape[1])
print('Final Number of Features: ', train_removed_all.shape[1])
```

**Alternative Option for Using all Methods**

Se non vogliamo eseguire i metodi di identificazione uno alla volta, possiamo usare identifica_all per eseguire tutti i metodi in una chiamata. Per questa funzione, dobbiamo passare in un dizionario di parametri da utilizzare per ogni singolo metodo di identificazione.
Il codice seguente esegue i passaggi precedenti in una chiamata.

```
fs = FeatureSelector(data = train, labels = train_labels)
fs.identify_all(selection_params = {'missing_threshold': 0.6, 'correlation_threshold': 0.98, 
                                   'task': 'classification', 'eval_metric': 'auc', 
                                     'cumulative_importance': 0.99})
train_removed_all_once = fs.remove(methods = 'all', keep_one_hot = True)
fs.feature_importances.head()
```

![image](https://user-images.githubusercontent.com/18244055/233360534-910a0794-34e7-40e1-b64a-bf85c46f7be4.png)

C'è una leggera discrepanza tra il numero di funzionalità rimosse perché l'importanza delle funzionalità è cambiata. Il numero di funzionalità identificate per la rimozione da mancante, single_unique e collineare rimarrà lo stesso perché sono deterministiche, ma il numero di funzionalità da zero_importance e low_importance può variare a causa dell'addestramento di un modello più volte


Funzioni usate:

```
def plot_metric(model,y_test, y_test_prob, y_test_pred):
    from sklearn.calibration import CalibratedClassifierCV, calibration_curve
    from sklearn.metrics import accuracy_score, precision_score, roc_auc_score, f1_score, confusion_matrix, roc_curve, recall_score, precision_recall_curve, plot_precision_recall_curve, average_precision_score
    plt.clf()
    plt.cla()
    plt.close()
    fig = plt.figure(constrained_layout=False, figsize=(16, 10))
    gs = gridspec.GridSpec(ncols=2, nrows=2, figure=fig)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    # Metrica di ottimizzazione
    lgb.plot_metric(model, metric='binary_logloss', ax=ax0)
    # Probabilità
    ax1.plot([0, 1], [0, 1], '--', color='gray') #ideale
    fraction_of_positives, mean_predicted_value = calibration_curve(y_test, y_test_prob, n_bins=10)
    ax1.plot(mean_predicted_value, fraction_of_positives, 's-', color='blue',label=' LightGBM')
    ax1.set_title('Probabilità')
    # Matrice di Confusione
    cf = confusion_matrix(y_test, y_test_pred)
    import seaborn as sns
    sns.heatmap(cf, annot=True, cmap='Blues', fmt=".1f",ax=ax2)
    ax2.set_title('Matrice di Confusione')
    #disp = ConfusionMatrixDisplay(cf, display_labels=['0', '1'])
    #disp.plot(ax=ax2)
    # Roc Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_test_prob, pos_label = 1)
    ax3.plot([0,1], [0,1], linestyle = '--')
    ax3.plot(fpr, tpr, label=f'AUC: {round(roc_auc_score(y_test, y_test_prob)*100, 1)}%')
    ax3.legend(loc='lower right')
    ax3.set_title('Roc Curve')
    plt.tight_layout(pad=5)
    plt.show()
    return

def f1(y_true, y_pred):
    y_pred = [1 if x>=.5 else 0 for x in y_pred]
    return '1-F1', 1-f1_score(y_true, y_pred, labels=np.unique(y_pred)), False

def get_schema(df):
    schema = df.dtypes.apply(lambda x: x.name).to_dict()
    dct2 = {}
    for c, t in schema.items():
        if t == 'object':
            dct2[c] = 'category'
        else:
            dct2[c] = t
    return dct2
    
def get_schema2(df):
    schema = {}
    for col in df.schema:
        schema[col.name] = col.dataType

    cols2 = []
    for c, t in schema.items():
        if str(t).startswith('Decimal'):
            cols2.append(F.col(c).cast('Double'))
        else:
            cols2.append(F.col(c))
    return df.select(cols2)
```

# Modelli Parallelizzati con udf Pyspark

Vedremo diverse parti:

* **Variabile Target**
* **Pyspark  Feature Preparation**
* **Feature Selection Pyspark**
* **Analisi Feature Selezionate**
* **Catboost parallelizzato con Pandas UDF**  
* **Distributed Grid Search di Catboost**
* **Distributed K-Fold Cross-Validation**
* **Shap Parallelizzato**
* **LightGbm Parallelizzato con Pandas UDF**
* **Valutazione Modello con Metriche Parallelizzate**

Mi sono creato un workbook in :

![image](https://user-images.githubusercontent.com/18244055/233364403-dc35d902-eaae-4800-b323-b456ecfea896.png)


**Variabile Target**

La prima cosa che faccio è vedere la distribuzione della variabile Target:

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

![image](https://user-images.githubusercontent.com/18244055/233364612-0ef56b15-9979-4bb5-8198-5bf4f1c7c43d.png)

Come vedi l’incidenza della variabile target è solo del **6,8%**. Simao difronte ad una classe sbilanciata.

**Pyspark Feature Preparation**

* **Identify_missing**
* **Identify_single_unique**
* **Elimina feature con valori maggiori del 99 percentile**
* **Elimina variabili con varianza Zero**

**Identify_missing**

```
features_missing_above_90=[]
total_rows = float(df.count())

for feature in df.columns:
    feature_nulls = df.filter(F.col(feature).isNull()).count()
    result = feature_nulls/total_rows
    if(result>0.7):
        features_missing_above_90.append(feature)
```

Mi restituisce una lista con più dello 0.70% di missing:

**identify_single_unique**

Elimno le colonne che hanno un solo valore:

```
from pyspark.sql.functions import approx_count_distinct
count_distinct_df=df.select([approx_count_distinct(x).alias("{0}".format(x)) for x in df.columns])
dict_of_columns = count_distinct_df.toPandas().to_dict(orient='list')
distinct_columns=[k for k,v in dict_of_columns.items() if v == [1]]

df=df.drop(*distinct_columns)
```

**Elimina feature con valori maggiori del 99 percentile**

Questa sezione tratta l'analisi dei valori continui nel contesto della preparazione delle caratteristiche. Più specificamente, esaminiamo la distribuzione delle colonne numeriche per tenere conto di valori estremi o non realistici. Molti modelli ML non gestiscono bene i valori estremi (vedi capitolo 13, quando discutiamo della normalizzazione delle caratteristiche). Proprio come abbiamo fatto con le colonne binarie, dedicare del tempo a valutare l'adattamento delle nostre colonne numeriche pagherà i dividendi poiché non forniremo informazioni sbagliate al nostro modello ML.
WARNING In questa sezione, elaboriamo valori estremi utilizzando le conoscenze che abbiamo sui dati. Non costruiamo un progetto generale da applicare indipendentemente dalla situazione. Una trasformazione incurante dei dati può introdurre anomalie nei tuoi dati, quindi assicurati di dedicare del tempo a comprendere il problema in questione.
Prima di poter iniziare ad esplorare la distribuzione delle nostre funzionalità continue, dobbiamo assicurarci che siano digitate correttamente (consultare il capitolo 6 per un aggiornamento sui tipi). Guardando indietro al nostro schema nel listato 12.2, a causa di alcuni dati disallineati, PySpark ha dedotto il tipo di colonna di rating e calories come una stringa, dove avrebbero dovuto essere numerici. Nel listato 12.11, una semplice UDF prende una colonna di stringa e restituisce True se il valore è un numero a virgola mobile (o un valore null: PySpark consentirà valori null in una colonna Double) e False in caso contrario. Lo sto facendo più come un'esplorazione che come una fase di pulizia in buona fede; poiché un valore di stringa in una di queste due colonne significa che i dati sono disallineati, eliminerò il record anziché tentare di risolverlo.

L'UDF sembra piuttosto complicato, ma se lo prendiamo con calma, è molto semplice. Restituisco True subito se il valore è nullo. Se ho un valore non null, provo a eseguire il cast del valore come float Python. Se fallisce, è falso!

Listing 12.11 Valori non numerici nelle colonne valutazione e calorie

```
from typing import Optional
  
@F.udf(T.BooleanType())
def is_a_number(value: Optional[str]) -> bool:
    if not value:
        return True
    try:
        _ = float(value)                         ❶
    except ValueError:
        return False
    return True
 
food.where(~is_a_number(F.col("rating"))).select(
    *CONTINUOUS_COLUMNS
).show()


# +---------+------------+-------+----+------+
# |   rating|    calories|protein| fat|sodium|
# +---------+------------+-------+----+------+
# | Cucumber| and Lemon "|   3.75|null|  null|   ❷
# +---------+------------+-------+----+------+
```

❶ Il trattino basso significa "esegui il lavoro, ma non mi interessa il risultato".
❷ Abbiamo un ultimo record di canaglia!

Abbiamo un singolo record canaglia rimanente (dannazione a quei fastidiosi CSV non allineati!) Che rimuovo nell'elenco successivo prima di lanciare con sicurezza le colonne come doppie. Le nostre colonne di funzionalità continue ora sono tutte numeriche.

Listating 12.12 Casting delle colonne rating e calorie in double

```
for column in ["rating", "calories"]:
    food = food.where(is_a_number(F.col(column)))
    food = food.withColumn(column, F.col(column).cast(T.DoubleType()))
 
print(food.count(), len(food.columns))
 
# 20048 680     ❶
```

❶ Un record perso

Ora vogliamo esaminare i valori effettivi per rimuovere eventuali valori ridicoli che interromperebbero il calcolo della media. Ripetiamo la tabella riassuntiva mostrata rapidamente durante la nostra esplorazione dei dati iniziale (listato 12.4) nel listato 12.13. Si vede subito che alcuni piatti sono sopra le righe!

Proprio come con le funzionalità binarie, dobbiamo usare il nostro giudizio per la migliore linea d'azione per affrontare questo problema di qualità dei dati. Potrei filtrare i record ancora una volta, ma questa volta limiterò i valori al 99° percentile, evitando valori estremi (e potenzialmente errati).

Listing 12.13 Osservando i valori nelle nostre colonne di funzionalità continue
```
food.select(*CONTINUOUS_COLUMNS).summary(
    "mean",
    "stddev",
    "min",
    "1%",
    "5%",
    "50%",
    "95%",
    "99%",
    "max",
).show()
 
# +-------+------------------+------------------+------------------+
# |summary|            rating|          calories|           protein|
# +-------+------------------+------------------+------------------+
# |   mean| 3.714460295291301|6324.0634571930705|100.17385283565179|
# | stddev|1.3409187660508959|359079.83696340164|3840.6809971287403|
# |    min|               0.0|               0.0|               0.0|
# |     1%|               0.0|              18.0|               0.0|
# |     5%|               0.0|              62.0|               0.0|
# |    50%|             4.375|             331.0|               8.0|
# |    95%|               5.0|            1318.0|              75.0|
# |    99%|               5.0|            3203.0|             173.0|
# |    max|               5.0|       3.0111218E7|          236489.0|
# +-------+------------------+------------------+------------------+
 
# +-------+-----------------+-----------------+
# |summary|              fat|           sodium|
# +-------+-----------------+-----------------+
# |   mean|346.9398083953107|6226.927244193346|
# | stddev|20458.04034412409|333349.5680370268|
# |    min|              0.0|              0.0|
# |     1%|              0.0|              1.0|
# |     5%|              0.0|              5.0|
# |    50%|             17.0|            294.0|
# |    95%|             85.0|           2050.0|
# |    99%|            207.0|           5661.0|
# |    max|        1722763.0|       2.767511E7|
# +-------+-----------------+-----------------+
```

Nell'elenco successivo, codifico i valori massimi accettabili per ciascuna colonna, quindi applico tali valori massimi in modo iterativo al dataframe.

Listing 12.14 Assegnazione del valore medio per quattro colonne continue

```
maximum = {
    "calories": 3203.0,                                  ❶
    "protein": 173.0,                                    ❶
    "fat": 207.0,                                        ❶
    "sodium": 5661.0,                                    ❶
}
 
for k, v in maximum.items():
    food = food.withColumn(
        k,
        F.when(F.isnull(F.col(k)), F.col(k)).otherwise(  ❷
            F.least(F.col(k), F.lit(v))
        ),
    )

```
❶ Ho codificato i valori qui per assicurarmi che la mia analisi sia coerente tra le esecuzioni. Se i dati cambiano, potrei voler ricontrollare se il 99° percentile è ancora una buona misura prima di automatizzare l'imputazione, ma per il momento sono a mio agio con quei valori esatti.

❷ Poiché voglio preservare i valori null, li conservo tramite una clausola when. La funzione minima si applicherà solo ai record non nulli.

Non esiste un modo infallibile per prendersi cura dei valori anomali o identificarli in primo luogo; 5.661 mg di sodio sono ancora criminalmente alti, ma più realistici considerando alcune ricette oltraggiose disponibili in natura. In questo capitolo, non ci tornerò, ma questo sarebbe un caso in cui lascerei alcune briciole di pane dopo aver completato un ciclo completo per modificare il mio approccio.

**NOTE** Che dire dell'imputazione **null**, come abbiamo fatto per le funzionalità binarie? PySpark fornisce un comodo meccanismo attraverso lo stimatore **Imputer**. Vediamo questo utile argomento nella sezione 12.3.1.

In questa sezione, abbiamo imputato record null a livello globale sul nostro set di dati. Abbiamo anche pulito le colonne delle caratteristiche categoriali usando una piccola UDF. Nella sezione successiva, torniamo alle colonne binarie per rimuovere le funzionalità a bassa frequenza.

**Elimina variabili con varianza Zero**

Seleziono le sole variabili numeriche

```
# Seleziono le variabili numeriche
variabili_numeriche =[nome for nome, tipo in df.dtypes if tipo not in ('string','date')]
```

Adesso mi creo un dizionario con nome delle variabili numeriche e :variance per poi metterlo in agg di aggregazione:

```
# mi calcolo un dizionario per poi mettere in agg    
diz = {}
for nf in variabili_numeriche:
    diz[nf] = 'variance'
print(diz)
```

```
{'label': 'variance', 'fl_prestito_in_essere': 'variance', 'fl_prestito_estinto_24m': 'variance', 'fl_prestito_estinto_24m_anticipatamente': 'variance'
```

Adesso mi calcolo la varianza per tutte le variabili numeriche

```
# calcolo la variance per tutte le variabili numeriche
varian = df.agg(diz)
varian.show()
```

![image](https://user-images.githubusercontent.com/18244055/233365629-6e47f98c-54fc-46cf-953e-18cc9ccf2795.png)
 

Adesso mi creo una lista con il nome delle variabili con varinza zero:

```
# lo porto in Pandas
varian_pandas = varian.toPandas()

variabili_con_zero_variance = []
for c in varian_pandas.columns:
    if varian_pandas[c].values == 0:
        variabili_con_zero_variance.append(c.replace('variance(','').replace(')',''))  

print(variabili_con_zero_variance)
print(f'numero variabili con zero variace = {len(variabili_con_zero_variance)}')
```


```
['prof_avg3m_cus_loanmort_bal', 'card_pre_operazionivarie_l3m_a', 'trans_cc_pos_nd_l3m_a', 'acct_cnt_viacard', 'trans_cc_neg_rimesse_l6m_a', 'prof_avg3m_cus_debcred_car_bal', 'trans_cc_pos_nd_l1m_n', 'trans_cc_neg_trading_l6m_a', 'prof_cus_insurance_bal_l6m', 'trans_cc_neg_trading_l6m_n', 'prof_avg3m_cus_acct_cred_lmt', 'trans_cc_neg_rimesse_l3m_a', 'all_trans_cc_pagabollettino_L3M_a', 'prof_cus_deb_cred_car_bal_l1m', 'prof_cus_loans_mort_bal_l3m', 'prof_cus_small_bus_cnt_l3m', 'all_trans_cc_pagabollettino_l1m_a', 'card_debit_operazionivarie_l1m_a', 'prof_cus_acct_cred_lmt_l1m', 'all_trans_cc_pagabollettino_L6M_a', 'trans_cc_neg_car_sca_titoli_l3m_a', 'trans_cc_neg_trading_l1m_a', 'trans_cc_neg_rimesse_l1m_n', 'trans_cc_neg_car_sca_titoli_l1m_a', 'trans_cc_neg_car_sca_titoli_l3m_n', 'avg_card_debit_operazionivarie_l6m', 'prof_avg3m_cus_small_bus_cnt', 'avg_card_pre_operazionivarie_l1m', 'trans_cc_neg_car_sca_titoli_l6m_n', 'prof_cus_insurance_bal_l3m', 'prof_avg3m_cus_insurance_bal', 'trans_cc_neg_rimesse_l6m_n', 'trans_cc_neg_trading_l3m_n', 'card_debit_operazionivarie_l3m_a', 'card_pre_operazionivarie_l6m_a', 'prof_cus_insurance_bal_l1m', 'avg_all_trans_cc_nd_l1m', 'avg_card_debit_operazionivarie_l1m', 'all_trans_cc_pagabollettino_L6M_n', 'trans_cc_neg_rimesse_l1m_a', 'trans_cc_pos_nd_l6m_n', 'avg_all_trans_cc_nd_L6M', 'trans_cc_pos_nd_l1m_a', 'all_trans_cc_pagabollettino_L3M_n', 'prof_cus_acct_cred_lmt_l6m', 'trans_cc_neg_car_sca_titoli_l6m_a', 'avg_all_trans_cc_nd_L3M', 'trans_cc_neg_rimesse_l3m_n', 'trans_cc_pos_nd_l3m_n', 'trans_cc_pos_nd_l6m_a', 'prof_cus_deb_cred_car_bal_l3m', 'prof_cus_loans_mort_bal_l1m', 'avg_card_pre_operazionivarie_l6m', 'fl_prestito_in_essere', 'all_trans_cc_pagabollettino_l1m_n', 'trans_cc_neg_trading_l1m_n', 'prof_cus_acct_cred_lmt_l3m', 'prof_cus_small_bus_cnt_l1m', 'card_pre_operazionivarie_l1m_a', 'avg_card_debit_operazionivarie_l3m', 'trans_cc_neg_car_sca_titoli_l1m_n', 'card_debit_operazionivarie_l6m_a', 'acct_cnt_telepass', 'trans_cc_neg_trading_l3m_a', 'prof_cus_loans_mort_bal_l6m', 'avg_card_pre_operazionivarie_l3m', 'prof_cus_deb_cred_car_bal_l6m', 'prof_cus_small_bus_cnt_l6m']

numero variabili con zero variace = 68
```

Sono 68 variabili, adesso le elimino:

```
df.drop(*variabili_con_zero_variance)
```

**Feature selection Spark**

Nel dataframe hai variabili categoriche che elimino per poi metterle nel modello e poi ho i missing adesso posso considerare i missing mettendoli nel vectorassembler con **handleInvalid="keep"**

```
def FeatureSelect(complete_2019_distinct_df):
    # 0 Elimino variabili inutili
    df = complete_2019_distinct_df.drop('dt_riferimento','customer_key','modello_di_riferimento','hh_key','fl_prestito_in_essere','fl_prestito_estinto_24m','fl_prestito_estinto_24m_anticipatamente')

    # 1 Variabili categoriche,le elimino  per poi metterle nel modello finale
    variabili_categoriche =[nome for nome, tipo in df.dtypes if (tipo =='string' and nome !='customer_key')] 
    df = df.drop(*variabili_categoriche )

    # nel dataframe ho i missing con vectorassember posso adesso anche inserirli con handleInvalid li prendo
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml import Pipeline
    colonne = [x for x in df.columns if x !='label']
    vecAssembler = VectorAssembler(inputCols= colonne, outputCol="features", handleInvalid="keep")
    #pipe = vecAssembler.transform(df)
    #df = df.select('label', 'features')
    from pyspark.ml.classification import RandomForestClassifier
    rf = RandomForestClassifier(labelCol="label", featuresCol="features")
    from pyspark.ml.evaluation import MulticlassClassificationEvaluator
    evaluator = MulticlassClassificationEvaluator()

    from pyspark.ml import Pipeline
    import pandas as pd

    pipeline = Pipeline(stages=[vecAssembler, rf])

    def ExtractFeatureImp(featureImp, dataset, featuresCol):
        list_extract = []
        for i in dataset.schema[featuresCol].metadata["ml_attr"]["attrs"]:
            list_extract = list_extract + dataset.schema[featuresCol].metadata["ml_attr"]["attrs"][i]
        varlist = pd.DataFrame(list_extract)
        varlist['score'] = varlist['idx'].apply(lambda x: featureImp[x])
        return(varlist.sort_values('score', ascending = False))

    mod = pipeline.fit(df)
    pred_train = mod.transform(df) ##get the predicted train values
    mod.stages[-1].featureImportances

    ss = ExtractFeatureImp(mod.stages[-1].featureImportances, pred_train, "features")

    return ss
```
![image](https://user-images.githubusercontent.com/18244055/233367046-91761084-a857-4a68-958d-85a58e64aca9.png)

**Analisi Feature Selezionate**

Una volta che hai la feature importance guardati la distribuzione rispetto alla variabile target ,l’ho fatto per le variabili continue più importanti:

```
import seaborn as sns
import matplotlib.pyplot as plt
sns.set()   
sns.set_style('whitegrid')
# https://arabicprogrammer.com/article/88922313914/
df = complete_2019_distinct_df.select('label','min_mesi_erogazione_pp','acct_mindt_finanziamenti','trans_cc_neg_prelievi_l1m_n','trans_cc_neg_prelievi_l3m_n')
X = df.toPandas()
y = X.pop('label')
X = X.to_numpy()

fig, axes = plt.subplots(1, X.shape[1], figsize=(15, 4))
for i in range(X.shape[1]):
    for label in (0, 1):
        sns.kdeplot(X[y == label, i], label=str(label), ax=axes[i])
    axes[i].legend(title='class')
    axes[i].set_xlabel('Feature x[{}]'.format(i))
    axes[i].set_ylabel('Density')

plt.tight_layout()
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/233368893-648a4590-728b-42e2-9510-85fa6453394e.png)

L’ho fatto per le prime quattro variabili più importanti.

**Catboost parallelizzato con Pandas UDF**

Questo esempio è il primo modello che devi fare per capire più o meno come va il modello e shap 

La prima cosa splitta in Train e Test:

```
def train_test(complete_2019_distinct_df):

    def stratified_split_train_test(df, frac, label, join_on, seed=42):

        fractions = df.select(label).distinct().withColumn("fraction", F.lit(frac)).rdd.collectAsMap()
        df_train = df.stat.sampleBy(label, fractions, seed)
        df_test = df.join(df_train, on=join_on, how="left_anti")
        
        for data, name in zip([df_train, df_test], ['train', 'test']):
            tot = data.count()
            tot1 = data.filter(F.col(label) == 1).count()
            tot0 = data.filter(F.col(label) == 0).count()
            s = "{} data dimension: {}, label 1: {:.2f}%, label 0: {:.2f}%"
            print(s.format(name.title(), tot, tot1 / tot * 100, tot0 / tot * 100))

        return df_train, df_test

    training_data, test_data = stratified_split_train_test(df=complete_2019_distinct_df, frac=0.8, label="label", join_on="customer_key")

    training_data = training_data.withColumn('training' ,F.lit('Y'))
    test_data = test_data.withColumn('training' ,F.lit('N'))
    return training_data.unionByName(test_data)
```

![image](https://user-images.githubusercontent.com/18244055/233369094-531dd05c-4808-40b4-9265-11924abf0164.png)

Mi sono creato la colonna train,valorizzata ad Y per il training e N per il test

![image](https://user-images.githubusercontent.com/18244055/233369124-4ac53e77-d023-4ca0-a15b-1ac8443f3027.png)
 
Adesso divido il train in 5 partizioni:

```
from pyspark.sql.window import Window
from pyspark.sql.functions import monotonically_increasing_id, ntile
# SPLITTO TRAIN  in 5 partizioni
N_FOLDS = 5
def split_by_row_index(df, num_partitions=N_FOLDS):
    t = df.withColumn('_row_id', monotonically_increasing_id())
    t = t.withColumn('_partition', ntile(num_partitions).over(Window.orderBy(t._row_id))) 
    return t

df = train_test.filter(F.col('training') == 'Y')
ss = split_by_row_index(df)
ss.groupby('_partition','label').agg(F.count("*").alias('n')).show()
return ss.drop('dt_riferimento','modello_di_riferimento','hh_key','training','_row_id')
```

```
+----------+-----+-----+
|_partition|label|    n|
+----------+-----+-----+
|         1|    0|70246|
|         1|    1| 5235|
|         2|    0|70359|
|         2|    1| 5122|
|         3|    0|70213|
|         3|    1| 5268|
|         4|    0|70390|
|         4|    1| 5091|
|         5|    0|70361|
|         5|    1| 5120|
+----------+-----+-----+
```

Adesso applico il modello con una UDF ad ogni simgola partizione

```
from pyspark.sql import functions as F
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier, Pool
from pyspark.sql import DataFrame
from pyspark.sql import functions as sf
from pyspark.sql.functions import pandas_udf
from pyspark.sql.types import *
from sklearn import datasets
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from pyspark.sql.types import StringType

def train_paral__1(train):
    df = train.drop('dt_riferimento','customer_key','modello_di_riferimento','hh_key') # è una colonna data che catbosst non gestisce
    # Enable Arrow-based columnar data transfers 
    # è molto veloce non vorrei che questa configurazione effettivamente aumente le prestazioni studia cosa fa
    # ci mette circa 5 minuti per fare un modello
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")

    # Declare the schema for the output of our function
    outSchema = StructType(
        [StructField('fold', IntegerType(), True),
        StructField('Accuracy', FloatType(), True),
        StructField('Auc_train', FloatType(), True),
        StructField('Auc_test', FloatType(), True),
        StructField('model_path', StringType(), True),
        ])

    # Decorate our function with pandas_udf decorator
    @pandas_udf(outSchema, sf.PandasUDFType.GROUPED_MAP)
    def run_model_by_fold(pdf):

        # 0. Get fold
        fold = pdf._partition.values[0]

        # 1. position variabili categoriche e cambio tipo
        y = pdf['label']
        X = pdf.drop('label',axis=1)

        posizione_features_categoriche= np.where(X.dtypes == np.object)[0]
        catColumns = [column for column in X.columns if X[column].dtype == 'object']
        for col in catColumns:
            X[col] = X[col].fillna('').astype('category')

        # 2. Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, 
                                                            y, 
                                                            test_size=0.2, 
                                                            random_state=42)

    
        
        # 3. Create model using the pandas dataframe
        params = {
        'cat_features': posizione_features_categoriche
        }

        model_c = CatBoostClassifier(**params)

        model_c.fit(X_train.values,
                    y_train.values,
                    eval_set=[(X_test, y_test)],
                    plot=False,
                    verbose=False)
        
        # 4. Evaluate the model
        accuracy = accuracy_score(model_c.predict(X_test), y_test)
        auc_train= roc_auc_score(y_train, model_c.predict_proba(X_train)[:,1])
        auc_test= roc_auc_score(y_test, model_c.predict_proba(X_test)[:,1])
        #auc = metrics.auc(fpr, tpr)

        # 5. Save Model
        model_path = 'model' + str(int(fold))

        # 6. Return results as pandas DF
        res = pd.DataFrame({'fold': fold,
                            'Accuracy': accuracy,
                            'Auc_train':auc_train,
                            'Auc_test':auc_test,
                            'model_path': model_path}, index=[0])
        #Posso pickled tutti i modelli e  salvarli in dataset risultante e poi applicarlo per partizione
        return res

    results = df.groupby("_partition").apply(run_model_by_fold)

    return results
```

Ecco il risultato di ogni singolo modello:
 
![image](https://user-images.githubusercontent.com/18244055/233369372-9d8ed1bc-4b15-4850-959b-b39c8fc63573.png)

```
# ci mette circa 5 minuti per fare un modello
spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
```

**Importante**: questa parta velocizza molto l’esecuzione e poi inserisci anche il cache() del dataframes
 
Salvo in una colonna ogni singolo modello con picke:

```
import lightgbm as lgb
import codecs
import base64
import pickle

def pickle_s_1(train):

    df = train.drop('customer_key')
    # Enable Arrow-based columnar data transfers 
    # è molto veloce non vorrei che questa configurazione effettivamente aumente le prestazioni studia cosa fa
    # ci mette circa 5 minuti per fare un modello
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")

    # Declare the schema for the output of our function
    outSchema = StructType(
        [StructField('fold', IntegerType(), True),
        StructField('Accuracy', FloatType(), True),
        StructField('Auc_train', FloatType(), True),
        StructField('Auc_test', FloatType(), True),
        StructField('model', StringType(), True),
        ])

    def run_model_by_fold(pdf: pd.DataFrame) -> pd.DataFrame:
        import codecs
        import base64
        import pickle
        # 0. Get fold
        fold = pdf._partition.values[0]

        # 1. position variabili categoriche e cambio tipo
        y = pdf['label']
        X = pdf.drop(['label','_partition'],axis=1)

        posizione_features_categoriche= np.where(X.dtypes == np.object)[0]
        catColumns = [column for column in X.columns if X[column].dtype == 'object']
        # importante nelle variabili categoriche non devi avere NaN in catboost ma devi metterli a missin altrimenti ti da errore
        # TypeError: must be real number, not NoneType
        X[catColumns] = X[catColumns].fillna('')

        # 2. Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, 
                                                            y, 
                                                            test_size=0.2, 
                                                            random_state=42)

        # 3. Create model using the pandas dataframe

        params = {
        'cat_features': posizione_features_categoriche
        }

        model_c = CatBoostClassifier(**params)

        model_c.fit(X_train.values,
                    y_train.values,
                    eval_set=[(X_test, y_test)],
                    plot=False,
                    verbose=False)
        
        # 4. Evaluate the model
        accuracy = accuracy_score(model_c.predict(X_test), y_test)
        auc_train= roc_auc_score(y_train, model_c.predict_proba(X_train)[:,1])
        auc_test= roc_auc_score(y_test, model_c.predict_proba(X_test)[:,1])




        # 5. Save Model Pickled
        s = codecs.encode(pickle.dumps(model_c), "base64").decode() 

        # 6. Return results as pandas DF
        res = pd.DataFrame({'fold': fold,
                            'Accuracy': accuracy,
                            'Auc_train':auc_train,
                            'Auc_test':auc_test,
                            'model':[s]})

        return res

    results = df.groupby("_partition").applyInPandas(run_model_by_fold, schema=outSchema)

    return results

```

![image](https://user-images.githubusercontent.com/18244055/233369631-3d1dbf79-d978-4ec0-ae9c-12e27d9e1cc0.png)
 

**Importante**

Per salvare il modello con **pickle** devi importarti  nella panda udf

```
@pandas_udf(outSchema, sf.PandasUDFType.GROUPED_MAP)
def run_model_by_fold(pdf):
    import codecs
    import base64
    import pickle

```
Come vedi nell’ultima colonna hai i picked dei modelli.

La prima cosa vedo la Feature importance, prendendo il modello con AUC più alto

```
def unnamed_3(pickle_s_1, train):
    from catboost import CatBoostClassifier, Pool
    import seaborn as sns
    import pickle
    import codecs
    import base64
    import matplotlib.pyplot as plt

    df = train.limit(100000).toPandas()
    y = df['label']
    X = df.drop(['label','_partition','customer_key'],axis=1)

    
    # estraggo ultimo modello
    
    pickled = pickle_s_1.orderBy(F.col('Auc_test').desc()).select('model').first()[0]
    ext = pickle.loads(codecs.decode(pickled.encode(), "base64"))

    posizione_features_categoriche= np.where(X.dtypes == np.object)[0]
    catColumns = [column for column in X.columns if X[column].dtype == 'object']
    for col in catColumns:
        X[col] = X[col].fillna('').astype('category')
    
    ft_importance = ext.get_feature_importance(Pool(X, y, cat_features=catColumns), prettified=True)
    # Prendo solo le prime 20
    ft_importance = ft_importance[:20]
    plt.figure(figsize=(20,20))
    sns.barplot(x=ft_importance['Feature Id'],
                y=ft_importance['Importances'])
    plt.title('CATBOOST FEATURE IMPORTANCE')
    plt.xticks(rotation=70)
    plt.show()

    return None
```
![image](https://user-images.githubusercontent.com/18244055/233369842-223fc9c8-64c2-4529-a237-bb153ef5de33.png)

Nb: per farlo ho dovuto ridurre il test a 10000 record 

Adesso applicco il miglio modello con AUC più alto al campione di Test :

```
from pyspark.sql.types import *
from pyspark.sql.functions import pandas_udf, PandasUDFType
import pandas as pd
def apply(test,  pickle_s_1):
    import pickle
    import codecs
    import base64
    df = test.withColumn("partition_id", F.spark_partition_id())
    
    # estraggo ultimo modello
    
    pickled = pickle_s_1.orderBy(F.col('Auc_test').desc()).select('model').first()[0]
    ext = pickle.loads(codecs.decode(pickled.encode(), "base64"))

    schema_= StructType([StructField('customer_key', StringType(), True),\
                         StructField('y_pred', LongType(), True),\
                         StructField('y_true', DoubleType(), True),
                         StructField('label', IntegerType(), True)
                         ])

    @pandas_udf(schema_, PandasUDFType.GROUPED_MAP)
    def apply_model(sample_pd):
        y = sample_pd['label']
        X = sample_pd.drop(['label','partition_id'],axis=1).set_index('customer_key')
        
        posizione_features_categoriche= np.where(X.dtypes == np.object)[0]
        catColumns = [column for column in X.columns if X[column].dtype == 'object']
        for col in catColumns:
            X[col] = X[col].fillna('').astype('category')

        pred = ext.predict(X)
        prob = ext.predict_proba(X)[:, 1]
        X = X.reset_index()
        X['y_pred'] = pred
        X['y_true'] = prob
        X['label'] = y
        df_train = X[['customer_key', 'y_pred', 'y_true','label']]
        return df_train
        
    results = df.groupby('partition_id').apply(apply_model)
    return results
```

![image](https://user-images.githubusercontent.com/18244055/233370005-3df776d3-3d7f-4b25-b21e-601fe72f5d7c.png)

Valuto le  performance:

```
df = apply.select("label","y_pred").toPandas()
binary_performances(df["label"],df["y_pred"])
return None

def binary_performances(y_true, y_prob, thresh=0.5, labels=['Positives','Negatives']):
    
    import seaborn as sns
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, auc, roc_curve
    
    shape = y_prob.shape
    if len(shape) > 1:
        if shape[1] > 2:
            raise ValueError('A binary class problem is required')
        else:
            y_prob = y_prob[:,1]
    
    plt.figure(figsize=[15,4])
    
    #1 -- Confusion matrix
    cm = confusion_matrix(y_true, (y_prob>thresh).astype(int))
    
    plt.subplot(131)
    ax = sns.heatmap(cm, annot=True, cmap='Blues', cbar=False, 
                     annot_kws={"size": 14}, fmt='g')
    cmlabels = ['True Negatives', 'False Positives',
               'False Negatives', 'True Positives']
    for i,t in enumerate(ax.texts):
        t.set_text(t.get_text() + "\n" + cmlabels[i])
    plt.title('Confusion Matrix', size=15)
    plt.xlabel('Predicted Values', size=13)
    plt.ylabel('True Values', size=13)
      
    #2 -- Distributions of Predicted Probabilities of both classes
    plt.subplot(132)
    plt.hist(y_prob[y_true==1], density=True, bins=25,
             alpha=.5, color='green',  label=labels[0])
    plt.hist(y_prob[y_true==0], density=True, bins=25,
             alpha=.5, color='red', label=labels[1])
    plt.axvline(thresh, color='blue', linestyle='--', label='Boundary')
    plt.xlim([0,1])
    plt.title('Distributions of Predictions', size=15)
    plt.xlabel('Positive Probability (predicted)', size=13)
    plt.ylabel('Samples (normalized scale)', size=13)
    plt.legend(loc="upper right")
    
    #3 -- ROC curve with annotated decision point
    fp_rates, tp_rates, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fp_rates, tp_rates)
    plt.subplot(133)
    plt.plot(fp_rates, tp_rates, color='orange',
             lw=1, label='ROC curve (area = %0.3f)' % roc_auc)
    plt.plot([0, 1], [0, 1], lw=1, linestyle='--', color='grey')
    tn, fp, fn, tp = [i for i in cm.ravel()]
    plt.plot(fp/(fp+tn), tp/(tp+fn), 'bo', markersize=8, label='Decision Point')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', size=13)
    plt.ylabel('True Positive Rate', size=13)
    plt.title('ROC Curve', size=15)
    plt.legend(loc="lower right")
    plt.subplots_adjust(wspace=.3)
    plt.show()

    tn, fp, fn, tp = [i for i in cm.ravel()]
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    F1 = 2*(precision * recall) / (precision + recall)
    results = {
        "Precision": precision, "Recall": recall,
        "F1 Score": F1, "AUC": roc_auc
    }
    
    prints = [f"{kpi}: {round(score, 3)}" for kpi,score in results.items()]
    prints = ' | '.join(prints)
    print(prints)
    
    return results
```
![image](https://user-images.githubusercontent.com/18244055/233370119-e3ab25d6-48ae-4e4a-bed1-9f2402af9ea0.png)

**Distributed Grid Search**

Nell'apprendimento automatico, gli iperparametri sono parametri i cui valori sono utilizzati per controllare l'architettura del modello e il suo processo di apprendimento. Spesso, durante l'addestramento di un modello, è necessario ottimizzare questi iperparametri ma, nonostante la capacità del ML di trovare parametri interni e soglie ottimali per le decisioni, gli iperparametri vengono impostati manualmente.

Se lo spazio di ricerca contiene troppe possibilità, è necessario dedicare una buona quantità di tempo a fare test per trovare la migliore combinazione di iperparametri. Un modo per accelerare questo compito è distribuire il processo di ricerca sui nodi di un cluster Spark.

Una domanda che sorge spontanea con questo approccio è: "**Ok, ma sto usando un algoritmo che non è ancora stato implementato su Spark, come posso distribuire questo processo con queste limitazioni?**". Non preoccupatevi! Siamo qui per rispondere a questa domanda!


Uilizzo il dataset contenente tutte le variabili tranne le variabili categoriche per questo esempio non le metteo:

```
    import pandas as pd

    from catboost import CatBoostClassifier

    from itertools import product

    from pyspark.sql import DataFrame
    from pyspark.sql import functions as sf
    from pyspark.sql.functions import pandas_udf
    from pyspark.sql.types import (
        DoubleType, FloatType, IntegerType, StringType, StructField, StructType
    )

    from sklearn.datasets import make_multilabel_classification
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split

    # 0 Elimino variabili inutili
    df = complete_2019_distinct_df.drop('dt_riferimento','customer_key','modello_di_riferimento','hh_key','fl_prestito_in_essere','fl_prestito_estinto_24m','fl_prestito_estinto_24m_anticipatamente')

    # 1 Variabili categoriche,le elimino  per poi metterle nel modello finale
    variabili_categoriche =[nome for nome, tipo in df.dtypes if (tipo =='string' and nome !='customer_key')] 
    df = df.drop(*variabili_categoriche )
```

Voglio testare questa combinazione di iperparamiter:

```
# lista degli iperparametri e creazione di un Dataframes conetente gli iperparamiter
values_range = list(
    product(
        [200, 210],
        [3, 4],
        [0.02, 0.07],
        ['MinEntropy', 'Uniform'],
        [1.0, 2.0],
        [0.5, 0.6],
    )
)
```


La prima cosa che viene fatta è crearsi un dataset contenente gli iperparamtri

```
schema = StructType(
    [
        StructField('iterations', IntegerType(), True),
        StructField('depth', IntegerType(), True),
        StructField('learning_rate', DoubleType(), True),
        StructField('feature_border_type', StringType(), True),
        StructField('l2_leaf_reg', FloatType(), True),
        StructField('subsample', FloatType(), True)
    ]
)

df_grid = spark.createDataFrame(data=values_range, schema=schema)
```

Sono 64 combinazioni

![image](https://user-images.githubusercontent.com/18244055/233370620-84a24404-5a91-445f-a395-658ada7dd60d.png)

È un dataframes di 64 righe che è la combinazione di tutti i parametri.

Adesso viene creata sul dataset che abbiamo appena creato una colonna che poi identificherà la partizione:

```
df_grid = df_grid.withColumn('replication_id', sf.monotonically_increasing_id())
print(f'number di combinazioni di hyperparameter : {df_grid.count()}')
```
![image](https://user-images.githubusercontent.com/18244055/233370700-7e5040f4-828f-46a1-92a6-992e6a36ed2f.png)

**number di combinazioni di hyperparameter : 64**

Ho 64 righe con in più la colonna replication_id .

Il mio dataset dei dati è composto da 467.425 record.Per ogni riga di iperparametro, vogliamo replicare i nostri dati in modo da poter elaborare successivamente ogni set di iperparametri individualmente.

```
df_replicated = df.crossJoin(df_grid)
print(f'numeri di righe del dataset replicato: {df_replicated.count()}')
```

Il mio dataset si è esploso per 64 partizioni, quindi 467.425 * 64 = 29.915.200 record

![image](https://user-images.githubusercontent.com/18244055/233370868-b8d673ae-fbb6-486b-bde3-eae76611c38b.png)
 

Hai il datset iniziale replicato per ogni combinzione di iperparamiter:

![image](https://user-images.githubusercontent.com/18244055/233370897-03e9456c-994a-4759-85bd-84e3b3a9f5b6.png)


**Importante**: Questa parte è molto onerosa, ci mette un pò di tempo l’esplosione,fallo in un workbook a parte.

Se vedi userai 7 worker con tutte le righe e colonne questo porta ad un out of memory.Per qiuesto motivo faccio un  sample,meglio altrimenti non funziona.Mi porto tutti gli 1 ed il 10% degli 0.

```
# Applying sampleBy() function
df = df.sampleBy("label", fractions={0: 0.10, 1: 1.0}, seed=123)
```

il resto rimane ugale.

Adesso ho ridotto, ho sempre 64 partizioni ma con meno righe e con lo stesso numero di colonne.

![image](https://user-images.githubusercontent.com/18244055/233371011-83fea60e-3697-4787-9198-ed7b1b21f29e.png)

Se nel caso dovessi avere degli outofmemory riduci ancora.

Ricordati visto che utilizzerai una udf di abilitare ottimizzatore arrow

```
spark.conf.set('spark.sql.execution.arrow.enabled', 'true')
```

La prima cosa ho definito una funzione del modello:

```
  #1. funzione modello 
  def train_and_evaluate_model(X_train, y_train, X_test, y_test, kwargs={}):
      from sklearn.metrics import accuracy_score, roc_curve
      from sklearn import metrics

      # split data
      X_train, X_eval, y_train, y_eval = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
      
      # create model
      model = CatBoostClassifier(
          eval_metric = 'AUC', # metric
          loss_function='Logloss',
          use_best_model=True,
          early_stopping_rounds=100,
          **kwargs
      )

      # fit model
      model.fit(X_train.values, y_train.values, eval_set=(X_eval, y_eval))
      
      # evaluate model
      fp_rates, tp_rates, _ = roc_curve(y_test, model.predict(X_test))
      roc_auc = metrics.auc(fp_rates, tp_rates)

      return roc_auc
```


Come vedi richiede **kwargs che sono i parametri da testare.

L'ultimo passo consiste nello specificare come ogni nodo Spark gestirà i dati. Per farlo, definiamo la funzione run_model. In pratica, estrae gli iperparametri e i dati dallo Spark DataFrame di ingresso, quindi addestra e valuta il modello, restituendone i risultati

```
    # declare the schema for the output of our function
    schema = StructType(
        [
            StructField('replication_id', LongType(),True),
            StructField('auc', FloatType(),True),
            StructField("iterations", IntegerType(), True),
            StructField("depth", IntegerType(), True),
            StructField("learning_rate", DoubleType(), True),
            StructField("feature_border_type", StringType(), True),
            StructField("l2_leaf_reg", FloatType(), True),
            StructField("subsample", FloatType(), True)
        ]
    )

    # decorate our function with pandas_udf decorator
    @pandas_udf(schema, sf.PandasUDFType.GROUPED_MAP)
    def hyperparameter_search(pdf):

        # get hyperparameter values
        kwargs = {
            'iterations': pdf.iterations.values[0],
            'depth': pdf.depth.values[0],
            'learning_rate': pdf.learning_rate.values[0],
            'feature_border_type': pdf.feature_border_type.values[0],
            'l2_leaf_reg': pdf.l2_leaf_reg.values[0],
            'subsample': pdf.subsample.values[0]
        }
        

        X = pdf.drop(["iterations","depth","learning_rate","feature_border_type","l2_leaf_reg","subsample"],axis=1)
        y = X.pop('label')
   

        # split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # get auc
        roc_auc = train_and_evaluate_model(X_train, y_train, X_test, y_test, kwargs)

        # return results as pandas DF
        kwargs.update({
            'replication_id': pdf.replication_id.values[0],
            'auc': roc_auc
        })
        results = pd.DataFrame([kwargs])

        return results
    
    results = cross_val.groupby('replication_id').apply(hyperparameter_search)
    return results
```

![image](https://user-images.githubusercontent.com/18244055/233371474-7043ee83-1a96-4676-bb30-393eab494efc.png)

Come vedi per ogni combinazione dei parametri ho l’AUC.Adesso per la Cross-validation selezionerò i parametri che mi danno AUC più alto
Il parametro stringa non funziona con il metodo che vedrai adesso non lo usare


**Distributed K-Fold Cross-Validation**

Una volta ottenuto un insieme ottimale di iperparametri, un altro compito importante è quello di eseguire una convalida incrociata K-Fold del modello per verificare se c’è dell'overfitting. Si testano i parametri selezionati su diversi dataset.Più fold si aggiungono a questo esperimento, più robusto sarà il modello. Tuttavia, dovrete dedicare più tempo all'addestramento dei modelli per ciascun fold. Ancora una volta, un modo per evitare la trappola del tempo è usare Spark e calcolare ogni fold in un singolo nodo del cluster Spark.

Questo avviene in modo molto simile a come distribuiamo la gread search, con la differenza che replichiamo il nostro set di dati in base al numero di folds. Quindi, se la nostra convalida incrociata utilizza 8 folds, il nostro set di dati sarà replicato 8 volte.

Il primo passo consiste nel definire il numero di fold che vogliamo utilizzare per la convalida incrociata del nostro modello.

```
N_FOLDS = 8
```

Dividiamo il nostro dafaframes in 8 samples

```
proportion = 1 / N_FOLDS
print(proportion)
```
```
0.125
```
Ogni samples sarà composto dal 12,5% dei dati totali.

```
splits = df.randomSplit([proportion] * N_FOLDS, 42)
```

Con randomSplit creo 8 samples 

Se vogliovedere esmpio il prim samples faccio

```
splits[0]
```

che è formato da 58.445 rows 

Se faccio 58.445*8 = 467.560 che è quasi il numero totale del nostro dataframes iniziale.

Adesso mi creo un dataframes dove hai la colonna fold che identifica la fold di appartenenza 

```
  df_folds = splits[0].withColumn('fold', F.lit(0))
  for i in range(1, N_FOLDS):
      df_folds = df_folds.union(
          splits[i].withColumn('fold', F.lit(i))
      )

```

Adesso il mio dataframes ha la colonna fold che identifica la fold di appartenenza:

![image](https://user-images.githubusercontent.com/18244055/233371879-f66f2aea-7f68-457d-b58d-8bb7396f4957.png)

Dopo la divisione, replichiamo il set di dati K-folds.

Adesso replichiamo i fold per 8 volte

```
df_numbers = spark.createDataFrame(pd.DataFrame(list(range(N_FOLDS)),columns=['replication_id']))
df_numbers.show()
df_replicated = df_folds.crossJoin(df_numbers)
```

![image](https://user-images.githubusercontent.com/18244055/233371976-88a3da56-3604-4710-aa3b-04c7b1288cd8.png)

Ogni fold adesso ha 8 partizioni,Il dataframes iniziale è esploso a 

![image](https://user-images.githubusercontent.com/18244055/233372013-71af3f9f-ad2e-484a-9f3a-a9037422c86d.png)
 

Nella funzione sottostante, definiamo i set di dati di training e di test in base a un **replication_id** e a un **fold_id**. Se il **replication_id** è uguale al **fold_id**, impostiamo questa fold come fold di test, mentre il resto delle fold vengono utilizzate come set di training.


Adesso prendo i miglio parametri selezionati dalla Gread-Search e li aggancio al dataset come colonne

```
# parametro modello 
ll = Gread_Serach_1.orderBy(F.desc('auc')).limit(1)
ll = ll.drop(*["replication_id","auc"])

df_replic_ = df_replicated.crossJoin(ll)
```

Ho la funzione del modello che come vedi in imput richiede i paramtri

```
#1. funzione modello 
def train_and_evaluate_model(X_train, y_train, X_test, y_test, kwargs={}):
    from sklearn.metrics import accuracy_score, roc_curve
    from sklearn import metrics

    # split data
    X_train, X_eval, y_train, y_eval = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    # create model
    model = CatBoostClassifier(
        eval_metric = 'AUC', # metric
        loss_function='Logloss',
        use_best_model=True,
        early_stopping_rounds=100,
        **kwargs
    )

    # fit model
    model.fit(X_train.values, y_train.values, eval_set=(X_eval, y_eval))
    
    # evaluate model
    fp_rates, tp_rates, _ = roc_curve(y_test, model.predict(X_test))
    roc_auc = metrics.auc(fp_rates, tp_rates)

    return roc_auc
```

Adesso applicho k-fold, a differenza di Grid Search qui utilizzo tutte le variabili 

**Importante** se vedi non utilizzo l’unico iperparametro string che ho utilizzato nella Gread-search che è
feature_border_type, altrimenti ho provato mi va in errore ,sembra che non puoi mettere parametri stringa in questo modo,da capire

```
# declare the schema for the output of our function
schema = StructType(
    [
        StructField('replication_id', IntegerType(), True),
        StructField('auc', FloatType(), True)
    ]
)

# decorate our function with pandas_udf decorator
@pandas_udf(schema, sf.PandasUDFType.GROUPED_MAP)
def cross_validation(pdf):
    
    # get repliaction id
    replication_id = pdf.replication_id.values[0]

    kwargs = {
        'depth':  pdf.depth.values[0],
        'learning_rate': pdf.learning_rate.values[0],
        'l2_leaf_reg': pdf.l2_leaf_reg.values[0],
        'subsample': pdf.subsample.values[0]        
    }
    

    columns = [x for x in pdf.columns if x not in (["label","replication_id","feature_border_type","fold","depth","learning_rate","l2_leaf_reg","subsample"])]

    X_train = pdf[pdf.fold != replication_id][columns]
    X_test = pdf[pdf.fold == replication_id][columns]
    y_train = pdf[pdf.fold != replication_id]['label']
    y_test = pdf[pdf.fold == replication_id]['label']
    

    # get accuracy
    auc = train_and_evaluate_model(X_train, y_train, X_test, y_test, kwargs)

    # return results as pandas DF
    results = pd.DataFrame([{
        'replication_id': replication_id,
        'auc': auc
    }])

    # save the model (if you want to retrieve it later)

    return results
results = df_replic_.groupby('replication_id').apply(cross_validation)
```

![image](https://user-images.githubusercontent.com/18244055/233377017-a945e9d0-d0ad-4d1b-b296-eb429acd355a.png)

Se Auc sono simili allora il modello è stabile .Come vedi sono simili quindi il modello non overfitta ed i parametri sono buoni.
La prima cosa che faccio è fare shap non paralellizzato scegliendo il modello migliore

```
from catboost import CatBoostClassifier, Pool
import seaborn as sns
import pickle
import codecs
import base64
import matplotlib.pyplot as plt
import shap  
from typing import Iterator, Tuple
from pyspark.conf import SparkConf

df = train.limit(10000)
y = df.select('label')
X = df.drop(*['label','customer_key','hh_key','_partition'])

####################################
#       Variabili Categoriche      #
####################################
# 1. identifico variabili categoriche
variabili_categoriche =[nome for nome, tipo in X.dtypes if (tipo =='string' and nome !='customer_key')]

# 2. Posizione variabili Categoriche
feat_index = X.columns
indici_colonne = range(len(X.columns))
ll =[x for x in zip(indici_colonne,feat_index)]
posizione_features_categoriche = [indice for indice,nome in ll if nome in variabili_categoriche]

# 3. in catboost nelle variabili categoriche non ci devono essere NaN 
X = X.fillna('', subset=variabili_categoriche)

columns_ = X.columns

# 4. estraggo ultimo modello

pickled = pickle_s_1.orderBy(F.col('Auc_test').desc()).select('model').first()[0]
model = pickle.loads(codecs.decode(pickled.encode(), "base64"))

ll = Pool(X.toPandas(), y.toPandas(), cat_features=posizione_features_categoriche)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(ll)
print(shap_values)
shap.summary_plot(shap_values, X.toPandas())
plt.tight_layout()
plt.show()
```

come vedi l’ho ho applicato su un semple di 10000 record

![image](https://user-images.githubusercontent.com/18244055/233380883-5d46fe91-2d10-4f94-a4dd-a3c694dba51f.png)

Adeso parallelizzo shap:

Ho fatto due metodi uno con nuova Pandas udf e altro con Pandas udf old metod ,i risultati sono gli stessi

```
def spark_2_1(train, pickle_s_1):
    from catboost import CatBoostClassifier, Pool
    import seaborn as sns
    import pickle
    import codecs
    import base64
    import matplotlib.pyplot as plt
    import shap  

    df = train
    y = df.select('label')
    X = df.drop(*['label','customer_key','hh_key','_partition'])
    
    ####################################
    #       Variabili Categoriche      #
    ####################################
    # 1. identifico variabili categoriche
    variabili_categoriche =[nome for nome, tipo in X.dtypes if (tipo =='string' and nome !='customer_key')]

    # 2. Posizione variabili Categoriche
    feat_index = X.columns
    indici_colonne = range(len(X.columns))
    ll =[x for x in zip(indici_colonne,feat_index)]
    posizione_features_categoriche = [indice for indice,nome in ll if nome in variabili_categoriche]

    # 3. in catboost nelle variabili categoriche non ci devono essere NaN 
    X = X.fillna('', subset=variabili_categoriche)

    
    # estraggo ultimo modello
    
    pickled = pickle_s_1.orderBy(F.col('Auc_test').desc()).select('model').first()[0]
    ext = pickle.loads(codecs.decode(pickled.encode(), "base64"))

    # estraggo gli ShapValues con pandas udf
    @pandas_udf(returnType=ArrayType(DoubleType()))
    def shap_calc(*cols):
        # cols sono delle series pandas con conca si crea un dataframes 
        X = pd.concat(cols, axis=1).values
        shap = ext.get_feature_importance(
            data=Pool(X, cat_features=posizione_features_categoriche),
            fstr_type="ShapValues"
        )
        return pd.Series(shap.tolist())

    spark_df = X.withColumn('shap_array', shap_calc(*X.columns))
    spark_df.show()

   
    
    df_with_shap_values = spark_df.select(
       
        *[F.col('shap_array').getItem(indice).alias(f"SHAP_{nome}") for indice,nome in ll] # SHAP for each feature col
    )

    return df_with_shap_values
```
L’output come vedi sono le colonne shap di tutte le variabili e di tutti i customer:

![image](https://user-images.githubusercontent.com/18244055/233381179-4750140c-1cb5-4866-8e1a-e17bd6d129cc.png)
 

Addesso plotto il summary plot degli shap value:

```
def unnamed_5(shap_pyspark_2_1):
    import numpy as np
    import matplotlib.pyplot as plt
    import shap  
    df = shap_pyspark_2_1.limit(100000)
    np_values = df.toPandas().to_numpy()
    shap.summary_plot(np_values, df.toPandas())
    plt.tight_layout()
    plt.show()
    return None
```

Come vedi ho divuto limitare il numero di record per plottare gli shap vale ,nel caso metti ultra driver memory

 
![image](https://user-images.githubusercontent.com/18244055/233381278-d410a951-7a1b-4d9a-bd6b-cd12b06d5249.png)


Importante mi sono posso anche tutte le colonne originali:

```  
df_with_shap_values = spark_df.select(
      *[F.col(str(c)).alias(f'{c}') for c in feat_index], # feature cols
      *[F.col('shap_array').getItem(indice).alias(f"SHAP_{nome}") for indice,nome in ll] # SHAP for each feature col
  )

```

È bastato aggiungere nella select la prima parte

* Shap udf secondo modo parallelizzato

```
def shap_Catoboost_1(train, pickle_s_1):
    from catboost import CatBoostClassifier, Pool
    import seaborn as sns
    import pickle
    import codecs
    import base64
    import matplotlib.pyplot as plt
    import shap  
    from typing import Iterator, Tuple
    from pyspark.conf import SparkConf

    df = train
    y = df.select('label')
    X = df.drop(*['label','customer_key','hh_key','_partition'])
    
    ####################################
    #       Variabili Categoriche      #
    ####################################
    # 1. identifico variabili Categoriche
    variabili_categoriche =[nome for nome, tipo in X.dtypes if (tipo =='string' and nome !='customer_key')]

    # 2. Posizione variabili Categoriche
    feat_index = X.columns
    indici_colonne = range(len(X.columns))
    ll =[x for x in zip(indici_colonne,feat_index)]
    posizione_features_categoriche = [indice for indice,nome in ll if nome in variabili_categoriche]

    # 3. in catboost nelle variabili categoriche non ci devono essere NaN 
    X = X.fillna('', subset=variabili_categoriche)

    columns_ = X.columns
    columns_for_shap_calculation =columns_
    
    # 4. estraggo ultimo modello
    
    pickled = pickle_s_1.orderBy(F.col('Auc_test').desc()).select('model').first()[0]
    model = pickle.loads(codecs.decode(pickled.encode(), "base64"))

    explainer = shap.TreeExplainer(model)

    def calculate_shap(iterator: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
        for X in iterator:
            yield pd.DataFrame(explainer.shap_values(Pool(X, cat_features=posizione_features_categoriche)),columns=columns_for_shap_calculation)

    return_schema = StructType()
    for feature in columns_for_shap_calculation:
        return_schema = return_schema.add(StructField(feature, FloatType()))

    shap_values = X.mapInPandas(calculate_shap, schema=return_schema)

  

    return shap_values
```

Anche in questo caso ho come output le le colonne shap di tutte le variabili e di tutti i customer:

![image](https://user-images.githubusercontent.com/18244055/233381586-4b4377ac-4c33-45e2-8a0d-84874a59b247.png)
 

Addesso plotto il summary plot degli shap value:

```
def unnamed_4_1( shap_Catoboost_1):
    import numpy as np
    import matplotlib.pyplot as plt
    import shap  
    df = shap_Catoboost_1.limit(100000)
    np_values = df.toPandas().to_numpy()
    shap.summary_plot(np_values, df.toPandas())
    plt.tight_layout()
    plt.show()
    return None
```

Come vedi ho divuto limitare il numero di record per plottare gli shap vale ,nel caso metti ultra driver memory:

 
![image](https://user-images.githubusercontent.com/18244055/233381664-753548ae-7c0f-4cb2-b7e5-d70c9902469a.png)


**LightGbm Parallelizzato con Pandas UDF**

Come fatto con Catboost ho applicato LighGbm alle 5 partizioni

```
import lightgbm as lgb
import codecs
import base64
import pickle

def light_pickle_1(train):
    df = train.drop('dt_riferimento','customer_key','modello_di_riferimento','hh_key','_row_id','training') # è una colonna data che catbosst non gestisce
    # Enable Arrow-based columnar data transfers 
    # è molto veloce non vorrei che questa configurazione effettivamente aumente le prestazioni studia cosa fa
    # ci mette circa 5 minuti per fare un modello
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")

    # Declare the schema for the output of our function
    outSchema = StructType(
        [StructField('fold', IntegerType(), True),
        StructField('Accuracy', FloatType(), True),
        StructField('Auc_train', FloatType(), True),
        StructField('Auc_test', FloatType(), True),
        StructField('model_path', StringType(), True),
        ])

    # Decorate our function with pandas_udf decorator
    @pandas_udf(outSchema, sf.PandasUDFType.GROUPED_MAP)
    def run_model_by_fold(pdf):
        import codecs
        import base64
        import pickle
        # 0. Get fold
        fold = pdf._partition.values[0]

        # 1. position variabili categoriche e cambio tipo
        y = pdf['label']
        X = pdf.drop(['label','_partition'],axis=1)

        posizione_features_categoriche= np.where(X.dtypes == np.object)[0]
        catColumns = [column for column in X.columns if X[column].dtype == 'object']
        for col in catColumns:
            X[col] = X[col].fillna('').astype('category')

        # 2. Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, 
                                                            y, 
                                                            test_size=0.2, 
                                                            random_state=42)

        
        # 3. Create model using the pandas dataframe
        n_features = X_train.shape[1]
        model = lgb.LGBMClassifier(
            class_weight='balanced',
            #is_unbalance=True,
            #boost_from_average=False,
            learning_rate=0.01,
            n_estimators=10000,
            subsample=1 - np.e**-1,
            subsample_freq=1,
            colsample_bytree=np.sqrt(n_features) / n_features,
            #num_leaves=7,
            importance_type='gain',
        )
        model.fit(X_train, y_train, eval_set=(X_test, y_test), eval_metric='auc', early_stopping_rounds=200)
        
       
        # 4. Evaluate the model
        accuracy = accuracy_score(model.predict(X_test), y_test)
        auc_train= roc_auc_score(y_train, model.predict_proba(X_train)[:,1])
        auc_test= roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
        #auc = metrics.auc(fpr, tpr)

        # 5. Save Model
        model_path = 'model' + str(int(fold))

        # 6. Return results as pandas DF
        res = pd.DataFrame({'fold': fold,
                            'Accuracy': accuracy,
                            'Auc_train':auc_train,
                            'Auc_test':auc_test,
                            'model_path': model_path}, index=[0])
        #Posso pickled tutti i modelli e  salvarli in dataset risultante e poi applicarlo per partizione
        return res

    results = df.groupby("_partition").apply(run_model_by_fold)

    return results
```

![image](https://user-images.githubusercontent.com/18244055/233381799-57ea4e3a-e26a-4c00-8571-d1bc4f3da495.png)

**Valutazione Modello con Metriche Parallelizzate**

Nel documento XgBoost Spark ho una serie di funzioni tra cui alcune parallelizzate per la valutazione dei modelli. Prendo il mio solito dataset del modelli del Compact è costruisco un modello lightGBM non Parallelizzato:

```
import pandas as pd
import seaborn as sns
from pyspark.mllib.evaluation import BinaryClassificationMetrics, MulticlassMetrics
sns.set()   
sns.set_style('whitegrid')
df = get_schema2(complete_2019_distinct_df).drop('modello_di_riferimento','customer_key','dt_riferimento','privacy_profilazione')

df = df.toPandas()
schema = get_schema(df)
df = df.astype(schema, copy=False)
y = df['label']
df = df.drop('label',axis=1)

X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=42, stratify = y)

# specify your configurations as a dict
params = {
        'boosting_type': 'gbdt',
        'objective': 'binary',
        'class_weight' : 'balanced',
        'learning_rate': 0.05,
        'n_estimators' :1000,
}
model = lgb.LGBMClassifier()
model.set_params(**params) 
model.fit(X_train, y_train,eval_set=[(X_train, y_train), (X_test, y_test)], eval_metric=[lambda y_true, y_pred:[f1(y_true, y_pred),precision(y_true, y_pred),recall(y_true, y_pred)],'auc'], early_stopping_rounds=200, verbose=100)

prob_train = model.predict_proba(X_train)[:, 1]
prob_val = model.predict_proba(X_test)[:, 1]
lgbm_prediction_train = np.where(prob_train > 0.5, 1, 0) #Turn probability to 0-1 binary output
lgbm_prediction_val = np.where(prob_val > 0.5, 1, 0) #Turn probability to 0-1 binary output 
```

Importante mi sono calcolato la probabilità e la previsione per il dataset di train e di test  che ho chiamato validation.
Adesso mi creo due dataframes Spark conentente tre colonne la label ,la probabilità e la previsione per il train ed il validation

``` 
 my_dict = {
    'label':y_train,
    'probability':prob_train,
    'prediction':lgbm_prediction_train
 }     

 preds_train = spark.createDataFrame(pd.DataFrame(my_dict))

 my_dict_val = {
    'label':y_test,
    'probability':prob_val,
    'prediction':lgbm_prediction_val
 }   

 preds_val = spark.createDataFrame(pd.DataFrame(my_dict_val))
```


Adesso viene applicata questa funzione ai due dataframes appena creati:

```
evaluate(preds_train,preds_val,'ligtgbm')
```

Questa funzione è compasta :

```
from pyspark.mllib.evaluation import BinaryClassificationMetrics, MulticlassMetrics
import seaborn as sns

firstelement=udf(lambda item: float(item[1]),FloatType())

def precision_recall(pred_df, col_name):
  """
  Output: precision, recall used in evaluation function
  """
  rdd_pred = pred_df.select([col_name, 'label']).rdd
  metrics_m = MulticlassMetrics(rdd_pred)
  precision = metrics_m.precision(1)
  recall = metrics_m.recall(label=1)
  f2 = metrics_m.fMeasure(1.0, 2.0)
  return (precision, recall, f2)

class CurveMetrics(BinaryClassificationMetrics):
  """
  Ref: shorturl.at/grLMO
  Helper function to plot pr & roc curves
  """
  def __init__(self, *args):
    super(CurveMetrics, self).__init__(*args)
  def _to_list(self, rdd):
    points = []
    # Note this collect could be inefficient for large datasets 
    # considering there may be one probability per datapoint (at most)
    # The Scala version takes a numBins parameter, 
    # but it doesn't seem possible to pass this from Python to Java
    for row in rdd.collect():
        # Results are returned as type scala.Tuple2, 
        # which doesn't appear to have a py4j mapping
        points += [(float(row._1()), float(row._2()))]
    return points
  def get_curve(self, method):
    rdd = getattr(self._java_model, method)().toJavaRDD()
    return self._to_list(rdd)

def threshold_tuning(valid_df):
  """
  Input: predicted df from a fitted model 
  Output: precision, recall used in evaluation function
  """
  pr_results = []
  preds_new = valid_df.withColumn('label',F.col('label').cast('float'))
  preds_new = preds_new.withColumn('pred_probability', F.col('probability'))
  thresholds = np.arange(start=0.1, stop=1.1, step=0.1)
  c = ['c1','c2','c3','c4','c5','c6','c7','c8','c9','c10']
  i=0
  for threshold in thresholds:
    preds_new = preds_new.withColumn(c[i], f.when(preds_new["pred_probability"].cast(DoubleType()) >= threshold , 1.0).otherwise(0.0).cast(DoubleType()))
    i = i+1
  for i in range(len(thresholds)-1):                       
    precision, recall, f2 = precision_recall(preds_new, c[i])
    pr_results.append((thresholds[i], precision, recall, f2))
  pr_df = pd.DataFrame(pr_results).rename(columns={0:'Threshold',1:'Precision',2:'Recall', 3:'f2-score'})
  return pr_df


def evaluate(preds_train, preds_valid, classifier_name):
  """
  Input: predicted model for train and validation set, classifier name
  Output: PySpark DataFrame of evaluation metrics for class 0, 1 
  Confusion Matrix, PR-Curve
  """
  rdd_train_b = preds_train.select('label','probability').rdd.map(lambda row: (float(row['probability']), float(row['label'])))
  rdd_valid_b = preds_valid.select('label','probability').rdd.map(lambda row: (float(row['probability']), float(row['label'])))
  rdd_train_m = preds_train.withColumn('prediction',F.col('prediction').cast('float'))\
                           .withColumn('label',F.col('label').cast('float')).select(['prediction', 'label']).rdd
 
  rdd_valid_m = preds_valid.withColumn('prediction',F.col('prediction').cast('float'))\
                           .withColumn('label',F.col('label').cast('float')).select(['prediction', 'label']).rdd
    
  metrics_b_train = BinaryClassificationMetrics(rdd_train_b)
  metrics_m_train = MulticlassMetrics(rdd_train_m)
  metrics_b_valid = BinaryClassificationMetrics(rdd_valid_b)
  metrics_m_valid = MulticlassMetrics(rdd_valid_m)

  # pull metrics
  results_pddf = pd.DataFrame({
                        ' '         : ['Train', 'Test'],
                        'PR AUC'    : [metrics_b_train.areaUnderPR, metrics_b_valid.areaUnderPR],
                        'ROC AUC'   : [metrics_b_train.areaUnderROC, metrics_b_valid.areaUnderROC],
                        'F0.5 Score': [metrics_m_train.fMeasure(label=1.0, beta=0.5), metrics_m_valid.fMeasure(1.0, beta=0.5)],
                        'F2 Score'  : [metrics_m_train.fMeasure(label=1.0, beta=2.0), metrics_m_valid.fMeasure(1.0, beta=2.0)],
                        'Recall'    : [metrics_m_train.recall(label=1), metrics_m_valid.recall(label=1)],
                        'Precision' : [metrics_m_train.precision(1), metrics_m_valid.precision(1)],
                        'Accuracy'  : [metrics_m_train.accuracy, metrics_m_valid.accuracy]
                        })
   

  results_pddf = results_pddf.set_index(' ')
  # print/plot results & pprint results
  pd.set_option("display.precision", 4)
  print(classifier_name)
  print(results_pddf.T)
  print('                                        Validation Plots')
  fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 12))
  
  # da qui in poi non va

  
  preds_valid_pr = threshold_tuning(preds_valid)
  # plot the Precision-Recall curve  
  sns.set(font_scale=1, style='whitegrid')
  sns.lineplot(x='Recall', y='Precision', data=preds_valid_pr, label='PR Curve', ax=axes[0,0])
  axes[0,0].set_title('Precision-Recall Curve')
  axes[0,0].legend()
   
  sns.lineplot(x='Threshold',y='Precision',data=preds_valid_pr,label='Precision',ax=axes[0,1])
  sns.lineplot(x='Threshold',y='Recall',data=preds_valid_pr,label='Recall',ax=axes[0,1])
  sns.lineplot(x='Threshold',y='f2-score',data=preds_valid_pr,label='F2',ax=axes[0,1])
  axes[0,1].vlines(0.5,0,1,color='red')  
  axes[0,1].set_xlabel('Threshold')
  axes[0,1].set_ylabel('Percentage')
  axes[0,1].set_title('Precision and Recall vs Threshold')
  axes[0,1].legend()
  
  # plot ROC AUC
  metrics_valid = CurveMetrics(rdd_valid_b)
  points_roc = metrics_valid.get_curve('roc')
  x_val = [x[0] for x in points_roc]
  y_val = [x[1] for x in points_roc]
  sns.lineplot(x_val, y_val, color='lightsteelblue',label='ROC AUC',ax= axes[1,0])
  axes[1,0].set_ylim([0.1, 1])
  axes[1,0].set_xlabel('1-Specificity')
  axes[1,0].set_ylabel('Recall')
  axes[1,0].set_title('ROC AUC curve (Validation)')
  axes[1,0].legend()
  
  # Plot confusion matrix
  cm = metrics_m_valid.confusionMatrix().toArray()
  confusion_matrix = pd.DataFrame(cm)
  sns.heatmap(confusion_matrix,annot=True,cmap='Blues',fmt=',',ax=axes[1,1])
  size = int(preds_valid.count())
  size = f'{size:,}'
  axes[1,1].set_title('Confusion Matrix - N={}'.format(size))
  axes[1,1].set_ylabel('Actual Values')
  axes[1,1].set_xlabel('Predicted Values')
  plt.show() 
```

![image](https://user-images.githubusercontent.com/18244055/233382274-00bb7ef2-daf8-4c38-aa16-666ce218205d.png)

Adesso nel grafico di Precision and recall vs Threshold ti dice che la soglia ottimale è 0.66 più o meno.

Funzioni utilizzate nel modello 

```
def get_schema(df):
    schema = df.dtypes.apply(lambda x: x.name).to_dict()
    dct2 = {}
    for c, t in schema.items():
        if t == 'object':
            dct2[c] = 'category'
        else:
            dct2[c] = t
    return dct2
    
def get_schema2(df):
    schema = {}
    for col in df.schema:
        schema[col.name] = col.dataType

    cols2 = []
    for c, t in schema.items():
        if str(t).startswith('Decimal'):
            cols2.append(F.col(c).cast('Double'))
        else:
            cols2.append(F.col(c))
    return df.select(cols2)

def f1(y_true, y_pred):
    y_pred = [1 if x>=.5 else 0 for x in y_pred]
    return '1-F1', 1-f1_score(y_true, y_pred, labels=np.unique(y_pred)), False

def precision(y_true, y_pred):
    y_pred = [1 if x>=.5 else 0 for x in y_pred]
    return '1-Precision', 1-precision_score(y_true, y_pred, labels=np.unique(y_pred)), False

def recall(y_true, y_pred):
    y_pred = [1 if x>=.5 else 0 for x in y_pred]
    return '1-Recall', 1-recall_score(y_true, y_pred, labels=np.unique(y_pred)), False

```





















































