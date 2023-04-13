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






