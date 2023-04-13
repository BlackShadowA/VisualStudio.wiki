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

