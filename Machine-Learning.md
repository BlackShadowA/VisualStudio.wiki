# Analisi Base delle Variabili

Vediamo adesso alcune analisi fatte per analizzare la base dati .
Si parte dalla tabella fgfidi perimetrata. Si scelgono i prodotti su cui fare analisi
```
def credito_al_consumo(fgfidi_pf_all_dedup):
    
    prodotti_credito_al_consumo = [
        'PP - Prestito Personale'
        , 'PF - Prestito Finalizzato'
        , 'CQ - Cessione del Quinto'
        , 'PA - Prestito Auto'
        , 'MI - Prestito Ipotecario Vitalizio'
    ]

    df = (
        fgfidi_pf_all_dedup
        .where( F.col('prodotto').isin(prodotti_credito_al_consumo))
    )

    return df
```

Si plottano i prodotti:

```
def barplot_prodotti(credito_al_consumo):
    import seaborn as sns
    import matplotlib.style as style
    import matplotlib.pyplot as plt
    style.use('fivethirtyeight')

    df = (
        credito_al_consumo
        .groupby('prodotto')
        .agg(F.count(F.lit(1)).cast('int').alias('nu_records'))
        .toPandas()
        .sort_values('nu_records')
    )

    fig = plt.figure(figsize=(21,9))
    ax = fig.add_subplot(111)
    barplot = sns.barplot(data=df, x='prodotto', y='nu_records', ax=ax, color='deepskyblue')

    # display values
    #for index, row in df.iterrows():
    #    barplot.text(row.prodotto, row.nu_records, round(row.nu_records,0), color='black', ha="center")

    #barplot.set_xticklabels(barplot.get_xticklabels(), rotation=90)
    plt.tight_layout()
    plt.show()

    return df
```
![image](https://user-images.githubusercontent.com/18244055/231668851-1804742e-9c72-4eaf-b2ba-0d02a0075615.png)

![image](https://user-images.githubusercontent.com/18244055/231668868-b772447e-f6e6-4cd4-962f-fc73ca977fa2.png)
 
Adesso plotta per anno a prescindere dal prodotto se ci sono delle emissioni anomale:

```
def plot_records_x_data_decorrenza(credito_al_consumo):

    import seaborn as sns
    import matplotlib.style as style
    import matplotlib.pyplot as plt

    style.use('fivethirtyeight')

    df = (
        credito_al_consumo
        .withColumn('year', F.year(F.col('FIDI_DATA_DECORR')))
        .groupby('year')
        .agg(F.count(F.lit(1)).alias('nu_records'))
        .toPandas()
    )
    df['year'] = df['year'].astype('int')

    fig = plt.figure(figsize=(21,9))
    ax = fig.add_subplot(111)
    barplot = sns.barplot(data=df, x='year', y='nu_records', ax=ax, color='deepskyblue')

    barplot.set_xticklabels(barplot.get_xticklabels(), rotation=90)
    plt.tight_layout()
    plt.show()

    return df
```
![image](https://user-images.githubusercontent.com/18244055/231668960-4f9114a7-17d2-47ac-b658-2ad2c54d2614.png)

Vede adesso a prescindere dal prodotto se ci sono annomese in cui sono stati erogati molti prodotti:
```
def plot_records_x_snapshot_date(credito_al_consumo):

    import seaborn as sns
    import matplotlib.style as style
    import matplotlib.pyplot as plt

    style.use('fivethirtyeight')

    df = (
        credito_al_consumo
        .withColumn('yearmonth', F.year(F.col('SNAPSHOT_DATE'))*100+F.month(F.col('SNAPSHOT_DATE')))
        .groupby('yearmonth')
        .agg(F.count(F.lit(1)).alias('nu_records'))
        .toPandas()
    )
    df['yearmonth'] = df['yearmonth'].astype('int')

    fig = plt.figure(figsize=(21,9))
    ax = fig.add_subplot(111)
    lineplot = sns.lineplot(data=df, x='yearmonth', y='nu_records', ax=ax, color='deepskyblue')

    #lineplot.set_xticklabels(lineplot.get_xticklabels(), rotation=90)
    plt.tight_layout()
    plt.show()

    return df
```
 
![image](https://user-images.githubusercontent.com/18244055/231669052-9aeb54b5-e6ea-47da-a338-5afd19fb7df9.png)
![image](https://user-images.githubusercontent.com/18244055/231669070-7a025db3-476f-4840-aff1-8576adc32363.png) 

Nel 202110 hai un picco

Per verificare se ci sono negli anni delle aperture anomale esempio dei picchi ,si crea dei quarter (quadrimesti) per anno di decorrenza e plotta:
```
def plot_prodotti_x_yearmonth(credito_al_consumo):

    import seaborn as sns
    import matplotlib.style as style
    import matplotlib.pyplot as plt
    style.use('fivethirtyeight')

    df = (
        credito_al_consumo
        .withColumn('yearquarter', F.year(F.col('FIDI_DATA_DECORR'))*100+F.quarter(F.col('FIDI_DATA_DECORR')))
        .groupby('yearquarter','prodotto')
        .agg(F.count(F.lit(1)).alias('nu_records'))
        .toPandas()
    )
    df['yearquarter'] = df['yearquarter'].astype('int')
    #df['nu_records'] = np.log(df['nu_records'])
    df = df.loc[df['yearquarter'] >= 201601]

    fig = plt.figure(figsize=(21,9))
    ax = fig.add_subplot(111)
    barplot = sns.barplot(data=df, x='yearquarter', y='nu_records', hue='prodotto', ax=ax)#, color='deepskyblue')
    barplot.set_xticklabels(barplot.get_xticklabels(), rotation=90)
    plt.yscale('log')
    plt.tight_layout()
    plt.show()

    return df

 ```
![image](https://user-images.githubusercontent.com/18244055/231669165-c1944fa6-d390-43e9-a8b1-057d410de728.png)

![image](https://user-images.githubusercontent.com/18244055/231669187-72fb3bc6-9853-4309-adcb-4c24317510ac.png)
 

Per quarter vede l’importo erogato
```
def plot_importo_erogato_x_yearquarter_personali(prestiti_personali):

    import seaborn as sns
    import matplotlib.style as style
    import matplotlib.pyplot as plt

    style.use('fivethirtyeight')

    df = (
        prestiti_personali
        .withColumn('yearmonth_quarter', F.year(F.col('FIDI_DATA_DECORR'))*100+F.quarter(F.col('FIDI_DATA_DECORR')))
        .groupby('yearmonth_quarter')
        .agg(F.avg(F.col("FIDI_IMPORTO_DELIBERATO")).alias('avg_importo_erogato'))
        .toPandas()
    )
    df['yearmonth_quarter'] = df['yearmonth_quarter'].astype('int')

    fig = plt.figure(figsize=(21,9))
    ax = fig.add_subplot(111)
    barplot = sns.barplot(data=df, x='yearmonth_quarter', y='avg_importo_erogato', ax=ax, color='deepskyblue')

    barplot.set_xticklabels(barplot.get_xticklabels(), rotation=90)
    plt.tight_layout()
    plt.show()

    return df
```
 
![image](https://user-images.githubusercontent.com/18244055/231669238-ca857403-db9c-42a7-9d33-6c6dc1953106.png)

Per ogni singolo prodotto plotta vediamo i prestiti finalizzati ,lo puoi fare per i prestiti e cessione: 
```
def plot_prestiti_finalizzati_x_yearmonth(prestiti_finalizzati):
    import seaborn as sns
    import matplotlib.style as style
    import matplotlib.pyplot as plt
    style.use('fivethirtyeight')

    df = (
        prestiti_finalizzati
        .withColumn('yearmonth_data_decorr', F.year(F.col('FIDI_DATA_DECORR'))*100+F.month(F.col('FIDI_DATA_DECORR')))
        .groupby('yearmonth_data_decorr')
        .agg(F.count(F.lit(1)).alias('nu_records'))
        .toPandas()
    )
    df['yearmonth_data_decorr'] = df['yearmonth_data_decorr'].astype('int')
    
    fig = plt.figure(figsize=(21,9))
    ax = fig.add_subplot(111)
    barplot = sns.barplot(data=df, x='yearmonth_data_decorr', y='nu_records', ax=ax, color='deepskyblue')

    barplot.set_xticklabels(barplot.get_xticklabels(), rotation=90)
    #plt.yscale('log')
    plt.tight_layout()
    plt.show()

    return df
```
![image](https://user-images.githubusercontent.com/18244055/231669286-7fd633c5-c35c-44b7-9e5b-6bb0745602c3.png)
![image](https://user-images.githubusercontent.com/18244055/231669307-318e03c8-5c9d-4b9d-a510-e5586642074a.png)

Lo fa per quarter partendo dal 2016
```
def plot_prestiti_finalizzati_x_yearquarter(prestiti_finalizzati):

    import seaborn as sns
    import matplotlib.style as style
    import matplotlib.pyplot as plt

    style.use('fivethirtyeight')

    df = (
        prestiti_finalizzati
        .withColumn('yearquarter', F.year(F.col('FIDI_DATA_DECORR'))*100+F.quarter(F.col('FIDI_DATA_DECORR')))
        .where(F.col('yearquarter') >= 201601)
        .groupby('yearquarter')
        .agg(F.count(F.lit(1)).alias('nu_records'))
        .toPandas()
    )
    df['yearquarter'] = df['yearquarter'].astype('int')
    
    fig = plt.figure(figsize=(21,9))
    ax = fig.add_subplot(111)
    barplot = sns.barplot(data=df, x='yearquarter', y='nu_records', ax=ax, color='deepskyblue')

    barplot.set_xticklabels(barplot.get_xticklabels(), rotation=90)
    #plt.yscale('log')
    plt.tight_layout()
    plt.show()

    return df
```
![image](https://user-images.githubusercontent.com/18244055/231669382-79e535ad-df8f-40a0-904a-de4a2552742a.png)


E poi media deliberato
```
def plot_importo_erogato_prestiti_finalizzati(prestiti_finalizzati):

    import seaborn as sns
    import matplotlib.style as style
    import matplotlib.pyplot as plt

    style.use('fivethirtyeight')

    df = (
        prestiti_finalizzati
        .withColumn('yearmonth_data_decorr', F.year(F.col('FIDI_DATA_DECORR'))*100+F.month(F.col('FIDI_DATA_DECORR')))
        .groupby('yearmonth_data_decorr')
        .agg(F.avg(F.col("FIDI_IMPORTO_DELIBERATO")).alias('avg_importo_erogato'))
        .toPandas()
    )
    df['yearmonth_data_decorr'] = df['yearmonth_data_decorr'].astype('int')

    fig = plt.figure(figsize=(21,9))
    ax = fig.add_subplot(111)
    barplot = sns.barplot(data=df, x='yearmonth_data_decorr', y='avg_importo_erogato', ax=ax, color='deepskyblue')

    barplot.set_xticklabels(barplot.get_xticklabels(), rotation=90)
    plt.tight_layout()
    plt.show()

    return df
```
![image](https://user-images.githubusercontent.com/18244055/231669434-88e49c6e-e614-4883-b55a-e97e1cd2340b.png)

E poi lo fa per quarter
```
def plot_importo_erogato_prestiti_finalizzati_yearquarter(prestiti_finalizzati):

    import seaborn as sns
    import matplotlib.style as style
    import matplotlib.pyplot as plt

    style.use('fivethirtyeight')

    df = (
        prestiti_finalizzati
        .withColumn('yearquarter', F.year(F.col('FIDI_DATA_DECORR'))*100+F.quarter(F.col('FIDI_DATA_DECORR')))
        .groupby('yearquarter')
        .agg(F.avg(F.col("FIDI_IMPORTO_DELIBERATO")).alias('avg_importo_erogato'))
        #.where(F.col('yearquarter') >= 201601)
        .toPandas()
    )
    df['yearquarter'] = df['yearquarter'].astype('int')

    fig = plt.figure(figsize=(21,9))
    ax = fig.add_subplot(111)
    barplot = sns.barplot(data=df, x='yearquarter', y='avg_importo_erogato', ax=ax, color='deepskyblue')

    barplot.set_xticklabels(barplot.get_xticklabels(), rotation=90)
    plt.tight_layout()
    plt.show()

    return df
```
![image](https://user-images.githubusercontent.com/18244055/231669494-5f184a12-9676-4060-a2ad-58384c945e0a.png)

 
Una cosa vista fare a Giulia di prometea è l’utilizzo della mediana al posto della media e fa un grafico di questo tipo,questo perché la media può essere alterata da outliers :
```
def prestiti_aperture_mediana_anno(prestiti):
    import seaborn as sns
    sns.set_theme()
    df = (
        prestiti
        .where(F.col("FLG_NUOVA_EROGAZIONE") == 1)
        .withColumn("year", F.year("SNAPSHOT_DATE"))
        .groupby("year")
        .agg(
            F.expr("percentile_approx(VALORE_ACQUISTO, 0.5)").alias("median"),
            F.count("KEY").alias("N")
        )
        .toPandas()
        .sort_values(["year"])
    )
    fig, ax = plt.subplots(figsize=(16,12))
    plt.rcParams.update({'font.size': 20})

    bar = ax.bar(df.year, df["median"], color="lightgreen", width=0.9)
    # Add counts above the two bar graphs
    for rect in bar:
        height = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2.0, height  / 2, f'{height:.0f}', ha='center', va='bottom')
    ax2 = ax.twinx()
    ax2.plot(df.year, df.N, marker="o", color="blue")
    #ax.axes.set_ylim(-0.5,110000)
    #ax2.axes.set_ylim(20000,52000)
    ax.set_xlabel('Anno decorrenza', fontsize=20)
    ax.set_ylabel("Mediana Importo Deliberato", fontsize=20)
    ax2.set_ylabel("# nuove aperture", fontsize=20)
    ax.tick_params(axis='both', labelsize=18)
    ax2.tick_params(axis='both', labelsize=18)

    plt.show()
    plt.grid()
```
![image](https://user-images.githubusercontent.com/18244055/231669560-b08a2f36-8793-47a6-a866-333d6bcd6deb.png)
 
La prima cosa da fare comunque è andare a vedere se ci sono delle anomalie nel conteggio per mese di erogazione:
```
def dates_each_month(fgfidi):
    import seaborn as sns
    sns.set_theme()
    plt.figure(figsize=(14, 8))
    df = (
        fgfidi
        .withColumn("month", F.last_day("snapshot_date"))
        .dropDuplicates(["month", "snapshot_date"])
        .groupby("month")
        .count()
        .toPandas()
        .sort_values(["month"])
    )
    plt.bar(df["month"].astype(str), df["count"], color="lightgreen", width=0.9)
    plt.xlabel("Observations months", fontsize=20)
    plt.ylabel("Count distinct dates for each month", fontsize=20)
    plt.tick_params(axis='both', labelsize=18)
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()
```
 
![image](https://user-images.githubusercontent.com/18244055/231669659-df63fa4c-959b-4a8a-80d6-9a8c539c1d7a.png)

Come vedi hai un doppio nel 2018-12-31.

Altro grafico interessante:
```
def count_IDs(fgfidi):
    import seaborn as sns
    sns.set_theme()
    df = (
        fgfidi
        .withColumn("KEY", F.concat(F.col("ndg"), F.lit("_"), F.col("nr_prog_fido")))
        .groupby("snapshot_date")
        .agg(F.count("ndg").alias("count"), F.countDistinct("KEY").alias("count_distinct"))
        .toPandas()
        .sort_values(["snapshot_date"]))
    plt.figure(figsize=(14,8))
    plt.plot(df["snapshot_date"], df["count"], color="blue", label="count IDs")
    plt.plot(df["snapshot_date"], df["count_distinct"], color="lightgreen", label="count distinct IDs")
    plt.xlabel("Snapshot Date", fontsize=20)
    plt.ylabel("Observations count", fontsize=20)
    plt.tick_params(axis='both', labelsize=18)
    plt.legend()
    plt.show()

```
 
![image](https://user-images.githubusercontent.com/18244055/231669857-8c1a0757-948b-42a9-a81b-fe49c279909c.png)


# Relazione con Variabile Target

Una cosa che hai nel documento sull’analisi delle variabili continua Age, che viene bucketizzata ed analizzata in funzione della variabile target.
 
```
age_labels = ['0-9', '10-19', '20-29', '30-39', '40-49', '50-59', '60-69', '70-79']
titanic_df['age_group'] = pd.cut(titanic_df.Age, range(0, 81, 10), right=False, labels=age_labels)
print titanic_df.groupby(['age_group']).Survived.mean()
```

![image](https://user-images.githubusercontent.com/18244055/231670421-f0a7c2ed-bc0e-42ab-bd78-97992f826164.png)

Come vedi la percentuale di sopravvissuti è maggiore nella fascia 0-9 ,i bimbi hanno la più alta probabilità di sopravvivenza


In Pyspark per fare la stessa cosa:

Prima bucketizzo:

```
from pyspark.ml.feature import Bucketizer
bucketBorders=[0,10,20,30,40,50,60,70,100]
bucketer=Bucketizer().setSplits(bucketBorders).setInputCol("Age").setOutputCol("Age_Buckets")
ff = bucketer.transform(dataF)
ff.show()
```
![image](https://user-images.githubusercontent.com/18244055/231670517-94c5f120-be11-4675-b4cc-62fc281bca88.png)
 
e poi faccio la media:

```

cont = ff.select('Age_Buckets').count()
raggruppo = ff.groupby('Age_Buckets').agg(F.count('*').alias('N'), \
                                          F.mean(F.col('Survived')).alias('means_surv'),\
                                          F.sum('Survived').alias('surv'))\
              .withColumn('%', (F.col('N')/ cont)*100)
fls =raggruppo.orderBy('Age_Buckets')
fls.show()
```

Anche se ho calcolato diverse cose la media è:
```
F.mean(F.col('Survived')).alias('means_surv')
```
 
![image](https://user-images.githubusercontent.com/18244055/231670686-3f626a7c-0e91-4b90-944d-d88bea9b92d8.png)


Che poi la media è la somma degli 1 diviso N ,per esempio 0.61 è dato da 38/62.

Posso una volta fatto con Pyspark lo schiacciamento il plot

```
ist =raggruppo.select('Age_Buckets','means_surv').toPandas()\
              .sort_values(by='Age_Buckets', ascending=True)

per_plot =ist.plot(kind='bar',x='Age_Buckets',y='means_surv')
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231670747-0a328ed2-1dd4-45fb-9d75-99172d2f0a41.png)


Come vedi a parte l’ultima 8.0 che prima non era presente ,perché devo raggruppare fino a 79 anni è evidente che chi ha tra 0-10 anni ha una più alta probabilità di sopravvivenza.

Posso anche plottarla così:
```
colors_list = ['#5cb85c','#5bc0de'] # nel caso ho una multiclasse con tre o quattro valori devi aggiungere qui altri tre o quattro valori
# Change this line to plot percentages instead of absolute values
ax = (percentuale_riga).plot(kind='bar',figsize=(15,4),width = 0.8,color = colors_list,edgecolor=None)
plt.legend(labels=percentuale_riga.columns,fontsize= 14)
plt.title("Percentage Survived in Age_group",fontsize= 16)

plt.xticks(fontsize=14)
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
![image](https://user-images.githubusercontent.com/18244055/231670827-31d03cd3-b0a4-48f2-97c6-4e0989645297.png)


Come vedi, i sopravvissuti sono maggiorni nella classe 0-9


Posso adesso fare includere insieme ad Age anche Sex:

```
# adesso lo vedo con un altra variabile
cont = ff.select('Age_Buckets').count()
raggruppo = ff.groupby('Age_Buckets','Sex').agg(F.count('*').alias('N'),\
                                                F.mean(F.col('Survived')).alias('means_surv'),\
                                                F.sum('Survived').alias('surv'))\
              .withColumn('%', (F.col('N')/ cont)*100)
fls =raggruppo.orderBy('Age_Buckets')
fls.show()
```

![image](https://user-images.githubusercontent.com/18244055/231670929-0c6ae5a2-1194-42ad-9bec-f27897f0e03c.png)
 

Come vedi le donne  a tutte le età hanno una probabilità maggiore di sopravvivenza.

# Analisi Variabili  e Selezione Variabili

* Analisi delle principali statistiche
* Analisi Grafica
* Selezione delle variabili con p-value
* Correlazione con Variabile Target
* Outliers

**1.Analisi delle principali statistiche**

La prima cosa prima di fare il modello che devi fare è analizzare tutte le variabili che hai a disposizione.
Ho creato una funzione che ti calcola tutte le statistiche delle variabili,vedi documento Funzione statistiche complete Dataframes Pyspark.docx
ho un dataFrames Pyspark dataF:

```
def statisitc_all(df):
    describe = df.describe().toPandas().T.reset_index()
    stat = spark.createDataFrame(describe.rename(columns=describe.iloc[0]).drop(describe.index[0])).withColumnRenamed('summary','Variabili').drop('count')
    missing = df.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns]).toPandas().T.reset_index()
    missing.columns = ['Variabili', 'N_missing']
    percNull = spark.createDataFrame(missing).withColumn('N',F.lit(df.count())).withColumn('%Null',(F.col('N_missing')/df.count()*100))
    df1 = percNull.join(stat ,['Variabili'])
    bounds = {
        c: dict(
            zip(["q1", "q3"], df.approxQuantile(c, [0.25, 0.75], 0))
        )
        for c,d in zip(df.columns, df.dtypes) if d[1] in ["bigint","double"]
    }

    for c in bounds:
        iqr = bounds[c]['q3'] - bounds[c]['q1']
        bounds[c]['min'] = bounds[c]['q1'] - (iqr * 1.5)
        bounds[c]['max'] = bounds[c]['q3'] + (iqr * 1.5)
    # bounds è un dizionario lo trasformo in un dataFramesPandas
    pdDataframes  = pd.DataFrame.from_dict(bounds).T.reset_index()
    pdDataframes.columns = ['Variabili', 'q1', 'q3', 'Lower bound', 'Upper bound'] 
    df2 = spark.createDataFrame(pdDataframes)  
    return df1.join(df2 , on =['Variabili'],how='left')

df_last = statisitc_all(dataF)
df_last.show(truncate=False)
```
![image](https://user-images.githubusercontent.com/18244055/231667009-533311fb-5142-4ce1-8640-0e0ff6558da8.png)
 
Sicuramente più interessante è vedere la distinzione della variabili per la variabile target. 
Basta filtare due dataframes per la variabile target se 1 o 0 e poi applicare la funzione  delle statistiche ed in fine mettere insieme i due dataframes.

```
non_sopravvissuti = statisitc_all(dataF.filter(F.col('Survived') == 0))\
                    .withColumn('Target', F.lit(0))

sopravvissuti = statisitc_all(dataF.filter(F.col('Survived') == 1))\
                .withColumn('Target', F.lit(1))

```
adesso unisco ,come vedi mi sono creato la variabile target per ditinguere gli 1 dagli 0.

```
df_All = non_sopravvissuti.unionByName(sopravvissuti)
df_All.orderBy('Variabili').show()
```

![image](https://user-images.githubusercontent.com/18244055/231667185-93a5fa95-6c90-4a14-bf49-7029605c463d.png)


sicuramente adesso posso fare delle prime valutazioni, vedere effettivamente se ci sono delle differenze in media e altro.

**2.Analisi Grafica**

Posso anche fare un plot con tutte le variabili numeriche e poi con le categoriche :

Per dividere le numeriche dalle categoriche prima di tutto vedo il tipo delle variabili con schema:

```
lista_numeriche = []
lista_categoriche =[]
fields = set((f.name, f.dataType) for f in dataF.schema)
for name, type in fields:
    if str(type) !='StringType':
        lista_numeriche.append(name)
    else:
        lista_categoriche.append(name)
         


print(lista_numeriche)
print(lista_categoriche)
```

['Parch', 'SibSp', 'Survived', 'Fare', 'Age', 'Pclass', 'PassengerId']
['Ticket', 'Name', 'Sex']
**Grafici variabili numeriche**

```
colonne =lista_numeriche

rows, cols = len(colonne), 2 #numero di righe quante seono le variabili e numero di colonne 2
fig, ax = plt.subplots(rows, cols,
                       sharex='row', 
                       sharey='col', figsize=(100,80))

fig.tight_layout(pad=3.0)
rr = range(len(colonne))
for row in zip(rr,colonne):
    for col in range(2):
        if col == 0: 
            ax[row[0], col].twinx().twiny().set_title(row[1], fontsize='large')
            sns.kdeplot(titanic[row[1]][titanic.Survived == 1], color="darkturquoise", shade=True,Label='Survived')
            sns.kdeplot(titanic[row[1]][titanic.Survived == 0], color="lightcoral", shade=True,Label='Not Survived')

        if col ==1:
            ax[row[0], col].twinx().twiny().set_title(row[1], fontsize='large')
            sns.violinplot(x='Survived', y=titanic[row[1]], data=titanic,legend_out=False) # metto .twinx() e twiny altrimenti i due grafici hanno le stesse scale e non vanno bene

fig.tight_layout()      
plt.show()
```


ho provato per farle entrare tutte ad aumentare figsize=(100,80)) ma forse ti conviene fare diversi grafici in uno solo tutti insieme non so se ti vengono bene.

 
![image](https://user-images.githubusercontent.com/18244055/231667431-5f35d4ba-0fb7-4d27-b777-94f42ea085b7.png)


Nel caso fanne 2 per ogni blocco:
Per le  due plotto Age e Fare

```
colonne =['Age','Fare']

rows, cols = len(colonne), 2 #numero di righe quante seono le variabili e numero di colonne 2
fig, ax = plt.subplots(rows, cols,
                       sharex='row', 
                       sharey='col', figsize=(15,8))

fig.tight_layout(pad=3.0)
rr = range(len(colonne))
for row in zip(rr,colonne):
    for col in range(2):
  if col == 0: 
            ax[row[0], col].twinx().twiny().set_title(row[1], fontsize='large')
            sns.kdeplot(titanic[row[1]][titanic.Survived == 1], color="darkturquoise", shade=True,Label='Survived')
            sns.kdeplot(titanic[row[1]][titanic.Survived == 0], color="lightcoral", shade=True,Label='Not Survived')

        if col ==1:
            ax[row[0], col].twinx().twiny().set_title(row[1], fontsize='large')
            sns.violinplot(x='Survived', y=titanic[row[1]], data=titanic,legend_out=False) # metto .twinx() e twiny altrimenti i due grafici hanno le stesse scale e non vanno bene


fig.tight_layout()      
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231667493-c32eebfe-8436-4837-a068-2c4b467850cb.png)



Importante: se la variabile presenta degli outliers ,potrebbe avere un grafico illegibile ,esempio:

 
![image](https://user-images.githubusercontent.com/18244055/231667517-89e5c620-6a23-4bdb-ba93-322888c80a5a.png)



Come vedi la variabile aFi ha dei valori enormi ,quello che puoi fare e elimnare questi valori oppure filatrali prima di fare il grafico

**Con Istogramma**
```
colonne =['Age','Fare']

titanic = titanic.dropna()

rows, cols = len(colonne), 2 #numero di righe quante seono le variabili e numero di colonne 2
fig, ax = plt.subplots(rows, cols,figsize=(15,8))

fig.tight_layout(pad=3.0)

rr = range(len(colonne))
for row in zip(rr,colonne):
    for col in range(2):

        if col == 0: 
            ax[row[0], col].twinx().twiny().set_title(row[1], fontsize='large')# metto .twinx() e twiny altrimenti i due grafici hanno le stesse scale e non vanno bene
            sns.kdeplot(titanic[row[1]][titanic.Survived == 1], color="darkturquoise", shade=True,Label='Survived')
            sns.kdeplot(titanic[row[1]][titanic.Survived == 0], color="lightcoral", shade=True,Label='Not Survived')
        
        if col ==1:
            ax[row[0], col].twinx().twiny().set_title(row[1], fontsize='large')
            sns.distplot(titanic[row[1]][titanic.Survived == 1] , color="skyblue")
            sns.distplot(titanic[row[1]][titanic.Survived == 0] , color="red")


fig.tight_layout() 
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231667595-2166f824-4d5c-425c-b4de-3f968e921a49.png)
 

come vedi i grafici sono un pò diversi perchè le scale sotto sono diverse.Pero capisci anche da questo ,non sono riuscito a fare altro.

**3.Selezione delle variabili con p-value**

Calcolare il p-value rispetto alla variabile target, lo calcola anche con variabili con missing.

```
from scipy import stats
df = pd.DataFrame(columns = ['Column','Chi-Square Test', 'P-Value']) #creo un dataframes vuoto con tre colonne
for i in [x for x in titanic.columns if x!= 'Survived']:
    table = pd.crosstab([titanic['Survived']], titanic[i])
    chi2, p, dof, expected = stats.chi2_contingency(table.values)
    data = [[i,float("{0:.5f}".format(chi2)), float("{0:.5f}".format(p))]] 
    df_ = pd.DataFrame(data, columns = ['Column','Chi-Square Test', 'P-Value']) 
    df =df.append(df_)

print(df)
```

con float("{0:.5f}".format(chi2) riduco i decimali a 5

![image](https://user-images.githubusercontent.com/18244055/231667726-50c0e9a1-ee59-48ec-87a4-8949e3a5f712.png)
 

Se P-value è inferiore a 0,05 la variabile è buona. Tre non lo sono.

Quello che puoi fare è mettere insieme questo con la correlazione con la variabile target e la feature importance del modello con tutte le variabili ,vedi se inserire lo shap di questo modello e poi selezionare in base a questi tre valori.

**4.Correlazione con Variabile Target**

Per calcolare la correlazione con la variabile target prima di farlo devi convertire i tipi di Pyspark altrimenti la correlazione viene fatta per non tutte le colonne. Importante non imputare i missing con 0
funziona comunque.

```
def schema(splitting):
    df =splitting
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

Escludo tutte le variabile categoriche:

```
df_p = df.drop('cust_segment_cd_desc').toPandas()
```

la mia variabile target si chiama label:

```
corr =df_p.corr()['label'] #filtro sulla colonna label cheè la variabile target
df = pd.DataFrame(corr).reset_index().rename(columns={'index': "colonne",'label': "valori"})
df['abs_valori'] = df.valori.abs()
```

Importante : se la variabile target non si chiama label ,devi sostituire qui
Creo alla fine un dataframe Spark:

```
return spark.createDataFrame(df).orderBy('abs_valori',ascending = False)
```
Ecco l’output:
![image](https://user-images.githubusercontent.com/18244055/231667929-47421aaf-9c1f-438d-985b-447cae32217e.png)

 
vedi alla fine abs_valori per ordinare ,hai comunque il segno che poi usare dopo per vedere con shap.

**4.Outliers**

Nella funzione sulle statistiche ho una parte in cui ho calcolato , 'q1', 'q3', 'Lower bound', 'Upper bound', che servono per calcolare Il metodo Interquartile Range, noto anche come IQR, è stato sviluppato da John Widler Turky, un matematico americano meglio conosciuto per lo sviluppo dell'algoritmo FFT e del box plot.

IQR è una misura della dispersione statistica, che è uguale alla differenza tra il 75° percentile e il 25° percentile. In altre parole:

* Calcolare il 1° quartile Q1
* Calcolare il 3° quartile Q3
* Calcolare IQR=Q3-Q1
Calcolare i limiti:
* Limite inferiore (Lower bound): Q1−1.5∗IQR
* Limite superiore(Upper bound):Q3+1.5∗IQR
* Segnalare tutti i punti al di fuori dei limiti come  outlier.

La prima cosa che devo fare è creare una lista con le variabili su cui voglio calcolare gli outliers:

```
variabili = ['Age','Fare']
```

devo usare queste due funzioni:

```
def calculate_bounds(df,features):
    bounds = {
        c: dict(
            zip(["q1", "q3"], df.approxQuantile(c, [0.25, 0.75], 0))
        )
        for c in features
    }

    for c in bounds:
        iqr = bounds[c]['q3'] - bounds[c]['q1']
        bounds[c]['min'] = bounds[c]['q1'] - (iqr * 1.5)
        bounds[c]['max'] = bounds[c]['q3'] + (iqr * 1.5)

    return bounds

def flag_outliers(df ,features):
    bounds = calculate_bounds(df,features)
    outliers = {}

    return df.select("*",
        *[
            F.when(
                ~F.col(c).between(bounds[c]['min'], bounds[c]['max']),
                "1"
            ).otherwise("0").alias(c+'_outlier')
            for c in features
        ]
    )
```

la prima funzione viene richiamata dalla seconda la seconda funzione vuole un dataframes spark è l’elenco delle variabili su cui voglio trovare gli outliers.
```
dataF_con_Outliers = flag_outliers(dataF, variabili)
dataF_con_Outliers .show()
```
variabili l’ho definito prima:

```
variabili = ['Age','Fare']
```
 
![image](https://user-images.githubusercontent.com/18244055/231668303-dd0419dd-e5cf-4ed9-981e-1bdfb987cd18.png)


come vedi ho due nuove variabili Age_outlier ,fare_outlier in cui ho segnato ad 1 i valori anomali secondo IQR

Posso decidere di eliminarli ,io prima li conterei e dopo caipre ,posso anche vedere se ci sono differenze tra gli 1 e gli 0 ,esempio delle Afi molto alte negli ! degli scoperti potrebbero essere degli outliers ,mentre se visti tutti 1 e 0 no. Puoi pensare di escluderli nel caso degli 1.Valuta.


_Per eliminare tutte le righe le cui colonne presentano degli outliers vedi il documento outliers._

# Analisi delle variabili Prima e post modello.

Vedremo 
* Variabili Numeriche
* Variabili Categoriche

**Variabili numeriche**

Prima di fare un modello devi analizzare le variabili ,esempio puoi concentrati su alcune in particolare o vedere le più importanti del modello.Vediamo esempio la variabile continua Age, labucketizzata ed analzzata in funzione della variabile target prima del modello
 
```
age_labels = ['0-9', '10-19', '20-29', '30-39', '40-49', '50-59', '60-69', '70-79']
titanic_df['age_group'] = pd.cut(titanic_df.Age, range(0, 81, 10), right=False, labels=age_labels)
print(titanic_df.groupby(['age_group']).Survived.mean())
```
![image](https://user-images.githubusercontent.com/18244055/231672047-0de29624-0f99-46ca-9576-f5a9e48f666b.png)


Come vedi la percentuale di sopravvissuti è maggiore nella fascia 0-9 ,i bimbi hanno la più alta probabilità di sopravvivenza

Adesso faccio il grafico:

```
per_hist = titanic_df.groupby('age_group').agg({'Survived':'mean'})
plot = per_hist.reset_index().plot(kind='bar', x='age_group', y='Survived')
plt.show()
```

nota bene il groupby è quasi uguale a quello di Pyspark in Pandas

![image](https://user-images.githubusercontent.com/18244055/231672163-4bda17d8-d327-431e-82b6-d85f89fbd7b5.png)

O più elegante è migliore vedere cosi:
```
# tr è un dataframes pandas
tr =titanic_df.groupby(['age_group','Survived']).age_group.count().unstack()
```
Importante ricordati di mettere la variabile target per seconda nel group by .
queto mi restituisce un Dataframes Pandas cosi :

 
![image](https://user-images.githubusercontent.com/18244055/231672280-ceca2824-f6e7-4b87-b9db-cc8b41e2bbd7.png)

poi mi calcolo la percentuale di riga
```
percentuale_riga = tr.div(tr.sum(1), axis=0)
```
![image](https://user-images.githubusercontent.com/18244055/231672349-4377faf5-c55b-4ae0-96ad-9cc81c2014f6.png)

Adesso plotto:

```
colors_list = ['#5cb85c','#5bc0de'] # nel caso ho una multiclasse con tre o quattro valori devi aggiungere qui altri tre o quattro valori
# Change this line to plot percentages instead of absolute values
ax = (percentuale_riga).plot(kind='bar',figsize=(15,4),width = 0.8,color = colors_list,edgecolor=None)
plt.legend(labels=percentuale_riga.columns,fontsize= 14)
plt.title("Percentage Survived in Age_group",fontsize= 16)

plt.xticks(fontsize=14)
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
![image](https://user-images.githubusercontent.com/18244055/231672413-a5f00a30-5e31-4d18-b893-9afa0b72ee2e.png)

Come vedi, i sopravvissuti sono maggiorni nella classe 0,1
**Adesso applico il modello:**
```
train = dataF.select('PassengerID','Survived','Pclass','Parch','Fare','Age','Sex')
passenger_id = train.toPandas()[['PassengerID','Pclass','Age']]#keep due colonne
x = train.toPandas().drop('Survived', axis =1)
y = train.toPandas().pop('Survived')

def get_schema(df):
    schema = df.dtypes.apply(lambda x: x.name).to_dict()
    dct2 = {}
    for c, t in schema.items():
        if t == 'object':
            dct2[c] = 'category'
        else:
            dct2[c] = t
    return dct2

#####################################################
# Train del modello                                 #
#####################################################
schema = get_schema(x)
x = x.astype(schema, copy=False)

print(x.dtypes)

model = lgb.LGBMClassifier(
    class_weight='balanced',
    #is_unbalance=True,
    #boost_from_average=False,
    learning_rate=0.01,
    n_estimators=10000,
    subsample=1 - np.e**-1,
    subsample_freq=1,
    #colsample_bytree=np.sqrt(n_features) / n_features,
    #num_leaves=7,
    importance_type='gain',
)

model.fit(x,y)
```

lo riapplico al train in questo caso,ma lo devi vedere sul test:

```
y_pred = np.round(model.predict(x)).astype(int)
output_df = pd.DataFrame({'Survived_pred': y_pred})
insieme = pd.concat([passenger_id,output_df],axis =1)
print(insieme)


     PassengerID  Pclass   Age  Survived_pred
0              1       3  22.0              0
1              2       1  38.0              1
2              3       3  26.0              1
3              4       1  35.0              1
4              5       3  35.0              0
..           ...     ...   ...            ...
886          887       2  27.0              0
887          888       1  19.0              1

```

Riapplico il bucket per age :

```
age_labels = ['0-9', '10-19', '20-29', '30-39', '40-49', '50-59', '60-69', '70-79']
insieme['age_group'] = pd.cut(insieme.Age, range(0, 81, 10), right=False, labels=age_labels)
```
e plotto:

```
per_hist = insieme.groupby('age_group').agg({'Survived_pred':'mean'})
plot = per_hist.reset_index().plot(kind='bar', x='age_group', y='Survived_pred')
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231672881-521e0093-be81-4bde-b2f1-3ddcd658c8d5.png)

**Faccio il confronto prima e dopo**
 
![image](https://user-images.githubusercontent.com/18244055/231673020-bbaea0dd-df89-451a-95dc-64f2f9587d3f.png)
![image](https://user-images.githubusercontent.com/18244055/231673045-e7b35a64-887a-4dd5-be53-9c9af1cacc94.png)

_Sono uguali ,ma potrebbe non essere cosi_

**In Pyspark faccio la stessa cosa:**

Prima bucketizzo:

```
from pyspark.ml.feature import Bucketizer
bucketBorders=[0,10,20,30,40,50,60,70,100]
bucketer=Bucketizer().setSplits(bucketBorders).setInputCol("Age").setOutputCol("Age_Buckets")
ff = bucketer.transform(dataF)
ff.show()
```
![image](https://user-images.githubusercontent.com/18244055/231673315-a2cc97cc-83d3-47c5-8384-938b146e0fef.png)

e poi faccio la media:

```
cont = ff.select('Age_Buckets').count()
raggruppo = ff.groupby('Age_Buckets').agg(F.count('*').alias('N'), \
                                          F.mean(F.col('Survived')).alias('means_surv'),\
                                          F.sum('Survived').alias('surv'))\
              .withColumn('%', (F.col('N')/ cont)*100)
fls =raggruppo.orderBy('Age_Buckets')
fls.show()
```
![image](https://user-images.githubusercontent.com/18244055/231673370-2a1e22ab-5992-4e5d-a79d-36a182bb6d21.png)

Anche se ho calcolato diverse cose la media è:

```
F.mean(F.col('Survived')).alias('means_surv')
```
 
Che poi la media è la somma degli 1 diviso N ,per esempio 0.61 è dato da 38/62.

Posso una volta fatto con Pyspark lo schaicciamento il plot
```
ist =raggruppo.select('Age_Buckets','means_surv').toPandas()\
              .sort_values(by='Age_Buckets', ascending=True)

per_plot =ist.plot(kind='bar',x='Age_Buckets',y='means_surv')
plt.show()
```
 
![image](https://user-images.githubusercontent.com/18244055/231673487-b1098f82-e042-406c-8c9f-8d111baf0fbf.png)

Come vedi a parte l’ultima 8.0 che prima non era presente ,perché devo raggruppare fino a 79 anni è evidente che chi ha tra 0-10 anni ha una più alta probabilità di sopravvivenza.



**Variabili categoriche**

Posso fare lo stesso per una variabile categorica esempio Pclass, pre modello:

```
per_analisi = dataF.groupBy('Pclass').agg(F.mean('Survived').alias('mean_sur'))
per_analisi.show()


+------+-------------------+
|Pclass|           mean_sur|
+------+-------------------+
|     1| 0.6296296296296297|
|     3|0.24236252545824846|
|     2|0.47282608695652173|
+------+-------------------+
```

come vedi i viaggiatori di prima classe sono sopravvissuti il 62%
faccio anche in questo caso il grafico:

```
per_hist = per_analisi.toPandas()
plot = per_hist.plot(kind='bar', x='Pclass', y='mean_sur')
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231673708-076dc5ca-d751-48ab-9c5b-088a55601e85.png)


ho circa piu del 60 % di sopravvissuti nella prima classe nella seconda quasi il 50%


Anche qui posso fare il grafico che è  maggiormanete utile ,per variabile categorica:

```
# tr è un dataframes pandas
tr =titanic_df.groupby(['Pclass','Survived']).Pclass.count().unstack()
percentuale_riga = tr.div(tr.sum(1), axis=0)

colors_list = ['#5cb85c','#5bc0de'] # nel caso ho una multiclasse con tre o quattro valori devi aggiungere qui altri tre o quattro valori
# Change this line to plot percentages instead of absolute values
ax = (percentuale_riga).plot(kind='bar',figsize=(15,4),width = 0.8,color = colors_list,edgecolor=None)
plt.legend(labels=percentuale_riga.columns,fontsize= 14)
plt.title("Percentage Survived in Pclass",fontsize= 16)

plt.xticks(fontsize=14)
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
![image](https://user-images.githubusercontent.com/18244055/231673997-59607c20-422a-4946-840e-9d7399467ed5.png)

Se li guardi i due grafici comunque ti danno la stessa informazione nella classe 2 ho il 63% di sopravvissuti.


Faccio lo stesso post:

```
per_analisi = insieme.groupby('Pclass').agg({'Survived_pred':'mean'})
per_hist =per_analisi.reset_index()
plot = per_hist.plot(kind='bar', x='Pclass', y='Survived_pred')
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/231674085-ef43ae79-1f86-4de8-81c0-84606ef445b3.png)
 

Se vedi bene prima di aveva messo la 2 classe dopo 


**Analisi tra due variabili**

Posso adesso fare includere insieme ad Age anche Sex:

```
# adesso lo vedo con un altra variabile
cont = ff.select('Age_Buckets').count()
raggruppo = ff.groupby('Age_Buckets','Sex').agg(F.count('*').alias('N'),\
                                                F.mean(F.col('Survived')).alias('means_surv'),\
                                                F.sum('Survived').alias('surv'))\
              .withColumn('%', (F.col('N')/ cont)*100)
fls =raggruppo.orderBy('Age_Buckets')
fls.show()
```
![image](https://user-images.githubusercontent.com/18244055/231674184-c6fb8bc3-022f-4741-ad3e-247b2604dcae.png)

 

Come vedi le donne a tutte le età hanno una probabilità maggiore di sopravvivenza.



