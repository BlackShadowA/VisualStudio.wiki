# Analisi Variabili 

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
