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

**Shap Parallelizzato**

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

![image](https://user-images.githubusercontent.com/18244055/233398496-048c1665-ba12-4fb0-bd9a-461f240ddb6d.png)


**Adesso parallelizzo shap:**

Ho fatto due metodi uno con nuova Pandas udf e altro con Pandas udf old metod ,i risultati sono gli stessi

**Shap udf primo modo parallelizzato**

```
def shap_pyspark_2_1(train, pickle_s_1):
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

 
![image](https://user-images.githubusercontent.com/18244055/233398920-31730254-0622-43f0-a9fa-5fbf73385d48.png)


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

![image](https://user-images.githubusercontent.com/18244055/233403675-0e9d926d-8b3a-4370-81f6-222ce270ba4d.png)
 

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

 
![image](https://user-images.githubusercontent.com/18244055/233403899-57d7664e-043c-4b2f-b22d-e33ce119119e.png)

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

 
![image](https://user-images.githubusercontent.com/18244055/233404011-284889b9-6d23-42a5-83aa-6ea35d0261ba.png)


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

![image](https://user-images.githubusercontent.com/18244055/233404191-f1a2daea-664b-4f96-a805-83b09f39d9b3.png)

 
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

![image](https://user-images.githubusercontent.com/18244055/233404535-13e37d00-4d6a-440c-af48-45b1203ff872.png)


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


# Imbalanced variabile target

Vedremo diversi metodi:

* **Metodo che per adesso utilizzo** 
* **Tecniche per afforntare problemi di imbalance variabile target**
* **Imbalance variabile target ottimizzazione F1**
* **Permutation Undersampling**
* **LightGBM parametri Imbalanced variabile target**
* **Imbalanced esempio logloss che cresce(hai utilizzo anche di sample_pos_weight)**


**Metodo che per adesso utilizzo**
In questo documento ho fatto e vedrai molti esempi di come cercare di trattare un metodo di classe sbilanciata.Per adesso utilizzo questo metodo 

 ``` 
class_weight='balanced'
 ``` 

L’ho usato nei miei modelli con LightGBM è il metodo di Manuel.
Tuttavia questo finisce per far pendere la bilancia nell'altra direzione sbagliata: quasi tutte le frodi vengono rilevate, ma ci saranno  molti falsi negativi.
Inoltre prima di fare qualsiasi valutazione di performance (AUC,F1 ed altro) nei casi di classi sbilanciate dovresti prima :
* Calibrare la probabilità (vedrai nel documento 08_Calibrazioni_probabilita
* Scegliere la migliore soglia (vedrai in 09_Migliore threshold per dati sbilanciati)

**La distribuzione di classi fortemente asimmetrica presente nei compiti di classificazione sbilanciati può comportare una distorsione ancora maggiore nelle probabilità previste poiché favoriscono eccessivamente la previsione della classe maggioritaria.**
 ``` 
class_weight = 'balanced'
 ``` 

Quando hai un modello sbilanciato hai usato per migliorare la matrice di confusione class_weight = 'balanced'
Se vedo gli output di un modello con **class_weight = 'balanced'**
   
![image](https://user-images.githubusercontent.com/18244055/233637345-2a8e6dcb-e99f-4caa-ba7b-1c7307bc32c3.png)

Se invece non uso **class_weight = 'balanced'**
 
![image](https://user-images.githubusercontent.com/18244055/233637424-ded3f272-2bc6-4de6-bab4-1e8856164e34.png)

Se noti hai lo stesso AUC 73,4 la differenza è la matrice di confusione . Se adesso nel modello dove non ho usato class_weight = 'balanced' cambio la theshold.

**thresh=0.1**
 
![image](https://user-images.githubusercontent.com/18244055/233637540-3fcac1be-0381-497f-b7e3-582443f442c8.png)


Come vedi l’AUC è sempre uguale la matrice di confusione migliora ,se adesso utilizzo un’altra threshold:

**thresh=0.07**
 
![image](https://user-images.githubusercontent.com/18244055/233637567-ba026eeb-c365-4914-a489-3049336e8bbb.png)


La matrice di confusione è quasi identica a quella con il modello in cui ho usato class_weight = 'balanced'
Ci sono diversi metodi per la scelta della theshold ottimale.
Adesso faccio una cosa in più divido in percentili la probabilità del modello con class_weight = 'balanced' e quello senza:

 ``` 
from pyspark.sql.window import Window
df = iperpar_auc

w = Window.orderBy(df.prob)
output = df.select('*', F.ceil(100 * F.percent_rank().over(w)).alias("Percentile"))

output = output.withColumn('PERCENTILE_', F.when(F.col('Percentile') == 0,F.lit(0)).otherwise(F.col('Percentile') - 1))

return output.groupby('PERCENTILE_').agg(F.count('*').alias('n'),F.sum('label').alias('positive'))
 ``` 

Ecco il confronto
 
![image](https://user-images.githubusercontent.com/18244055/233637698-575a97d4-b932-44b6-b78a-5f3b4c2eac11.png)

Come vedi I due modelli sono quasi identici,quindi puoi evitare di usare class_weight = 'balanced' 

**Tecniche per afforntare problemi di imbalance variabile target**
Vedremo i seguenti esempi che presentano alcuni metodi per frontare casi in cui la variabile target è sbilanciata:

* **Imbalance variabile target ottimizzazione F1**
* **Permutation Undersampling**

**Imbalance variabile target ottimizzazione F1**
Ho una varibile target sblanciata

![image](https://user-images.githubusercontent.com/18244055/233637856-717df921-8250-40ce-bb11-03d114a471d7.png)
 
Applico una regressione logistica e la valuto con la matrice di confusione

``` 
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
from mlxtend.plotting import plot_decision_regions, plot_confusion_matrix
from matplotlib import pyplot as plt

lr = LogisticRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)
# Evaluate the model
print(classification_report(y_test, y_pred))
plot_confusion_matrix(confusion_matrix(y_test, y_pred))
``` 

![image](https://user-images.githubusercontent.com/18244055/233638620-a3f81bed-d4d0-4662-96ab-ba7ad19e2e40.png)

 
Una possibilità è dire alla regressione logistica che c'è uno squilibrio di classe e attribuire pesi agli errori proporzionali allo squilibrio di classe. Suggerimenti di documentazione che dovrebbero aiutare.**Tuttavia questo finisce per far pendere la bilancia nell'altra direzione sbagliata: quasi tutte le frodi vengono rilevate, ma ci saranno  molti falsi negativi.**

``` 
lr = LogisticRegression(class_weight='balanced')

# Fit..
lr.fit(X_train, y_train)

# Predict..
y_pred = lr.predict(X_test)

# Evaluate the model
print(classification_report(y_test, y_pred))
plot_confusion_matrix(confusion_matrix(y_test, y_pred))
``` 

![image](https://user-images.githubusercontent.com/18244055/233639024-8ac60bdb-1f98-4703-b779-2ed9086da712.png)
 
che è il caso che succede a me nei modelli .Quando metto in **LightGBM class_weight ='balanced'**
Possiamo anche regolare manualmente i pesi delle classi per trovare un migliore compromesso tra falsi positivi, falsi negativi e casi di frode rilevati. Il punteggio F1 è una metrica che tenta di prendere quel compromesso.Di seguito esploriamo l'effetto della ponderazione sul punteggio F1 per capire l'optimum.

```
from sklearn.model_selection import GridSearchCV

weights = np.linspace(0.05, 0.95, 20)

gsc = GridSearchCV(
    estimator=LogisticRegression(),
    param_grid={
        'class_weight': [{0: x, 1: 1.0-x} for x in weights]
    },
    scoring='f1',
    cv=3
)
grid_result = gsc.fit(X, y)

print("Best parameters : %s" % grid_result.best_params_)

# Plot the weights vs f1 score
dataz = pd.DataFrame({ 'score': grid_result.cv_results_['mean_test_score'],
                       'weight': weights })
dataz.plot(x='weight')
```

![image](https://user-images.githubusercontent.com/18244055/233639210-97d551d2-26fa-4f32-b945-1b6f5e2b34ee.png)


Ora creiamo una regressione logistica con i parametri ottimali che abbiamo scoperto sopra e tracciamo nuovamente i risultati. Questa versione si traduce in un compromesso più equilibrato tra falsi positivi, falsi negativi e individuazione di casi di frode.

```
lr = LogisticRegression(**grid_result.best_params_)

# Fit..
lr.fit(X_train, y_train)

# Predict..
y_pred = lr.predict(X_test)

# Evaluate the model
print(classification_report(y_test, y_pred))
plot_confusion_matrix(confusion_matrix(y_test, y_pred))
```

![image](https://user-images.githubusercontent.com/18244055/233639354-4970c325-1477-4d52-83e0-164b2db2e094.png)


Come vedi è molto meglio hai pochi falsi positive è molti 1 meno di prima ma va bene.

Un altro approccio consiste nel ricampionare i dati per bilanciare le classi positive/negative. Ciò dovrebbe risultare simile alla ponderazione. Vediamo cosa fa: 

```
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline

pipe = make_pipeline(
    SMOTE(),
    LogisticRegression()
)

# Fit..
pipe.fit(X_train, y_train)

# Predict..
y_pred = pipe.predict(X_test)

# Evaluate the model
print(classification_report(y_test, y_pred))
plot_confusion_matrix(confusion_matrix(y_test, y_pred))
```
 
![image](https://user-images.githubusercontent.com/18244055/233639464-2bec23e6-5bf2-412b-8015-2562ccbefa81.png)


Quindi l'approccio SMOTE soffre di un problema simile all'autobilanciamento dei pesi tramite sklearn LogisticRegression. Risulta in molte false segnalazioni di frode.
Possiamo sintonizzare il ricampionamento SMOTE e ottenere un effetto simile...

```
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning) 

pipe = make_pipeline(
    SMOTE(),
    LogisticRegression()
)

weights = np.linspace(0.005, 0.05, 10)

gsc = GridSearchCV(
    estimator=pipe,
    param_grid={
        #'smote__ratio': [{0: int(num_neg), 1: int(num_neg * w) } for w in weights]
        'smote__ratio': weights
    },
    scoring='f1',
    cv=3
)
grid_result = gsc.fit(X, y)

print("Best parameters : %s" % grid_result.best_params_)

# Plot the weights vs f1 score
dataz = pd.DataFrame({ 'score': grid_result.cv_results_['mean_test_score'],
                       'weight': weights })
dataz.plot(x='weight')
```

**Best parameters : {'smote__ratio': 0.015000000000000003}**

![image](https://user-images.githubusercontent.com/18244055/233639565-11426a9a-787e-4b7f-8f42-8ba98c7c37a3.png)

 
Formiamo adesso un modello con i parametri migliori scoperti e vediamo come funziona!
```
pipe = make_pipeline(
    SMOTE(ratio=0.015),
    LogisticRegression()
)

pipe.fit(X_train, y_train)
# Predict..
y_pred = pipe.predict(X_test)
# Evaluate the model
print(classification_report(y_test, y_pred))
plot_confusion_matrix(confusion_matrix(y_test, y_pred))
```

![image](https://user-images.githubusercontent.com/18244055/233639658-7deea187-112e-458b-a7f5-f8cbd49a06fc.png)

Per concludere questa indagine. È possibile rilevare una discreta quantità di casi di frode utilizzando il classificatore di regressione logistica. Il fatto è che devi affrontare lo squilibrio di classe (molte non frodi vs poche frodi). Ho mostrato due strategie di successo per affrontarlo e come regolarlo.

**In Palantir ho applicato il primo metodo cercando il miglior valore di F!,usando un greadsearch,il seondo metodo oversampling lo trovi dopo nella parte dei parametri LightGBM per classi sbilanciate**

```
from __future__ import absolute_import, division, print_function, unicode_literals
from foundry_ml import Model, Stage
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV

def modello_base_2_1_1(complete_2019_distinct_df):
    from sklearn.model_selection import train_test_split
    import lightgbm as lgb
    import numpy as np
    import matplotlib.pyplot as plt 
    from sklearn.metrics import roc_auc_score
    df = get_schema2(complete_2019_distinct_df).drop('modello_di_riferimento','customer_key','dt_riferimento','privacy_profilazione')
    
    df = df.toPandas()
    schema = get_schema(df)
    df = df.astype(schema, copy=False)
    y = df['label']
    df = df.drop('label',axis=1)
    print(df.info())
    

    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=42, stratify = y)

    def f1(y_true, y_pred):
        y_pred = [1 if x>=.5 else 0 for x in y_pred]
        return '1-F1', 1-f1_score(y_true, y_pred, labels=np.unique(y_pred)), False

    #questi paramtri li devi mettere qui perchè vanno nel metodo .fit
    fit_params ={
        'eval_set': (X_test, y_test),
        'eval_metric':[lambda y_true, y_pred:[f1(y_true, y_pred)]],
        'early_stopping_rounds':1000
    }

    #qui i paramteri da ricercare ,tutti i modelli che metti qui devono essere messi come lista []
    gridParams = {
        'scale_pos_weight': [1,2,3]

    }

    gsc = GridSearchCV(
        estimator=lgb.LGBMClassifier(
            boosting_type = 'gbdt',
            n_estimators=500,
            metric = ['1-F1'],
            learning_rate =  0.05,
            num_leaves =  16,
            random_state = 501,
            colsample_bytree = 0.65,
            subsample = 0.7,
            reg_alpha = 1,
            reg_lambda = 1
        ),
        param_grid=gridParams,
        scoring='f1',
        cv=3
    )
    grid_result = gsc.fit(X_train, y_train,  **fit_params)

    y_prob= grid_result.predict_proba(X_test)[:, 1]
    y_pred = grid_result.predict(X_test)

    print(grid_result.best_params_)
    print(grid_result.best_score_)
    print(grid_result.cv_results_)

    dataz = pd.DataFrame({ 'score': grid_result.cv_results_['mean_test_score'],#è
                           'weight': grid_result.cv_results_['param_scale_pos_weight']})
    print(dataz)

    from sklearn import metrics
    auc = metrics.roc_auc_score(y_test, y_prob)
    print(f'Auc test = {auc}')
    cm = metrics.confusion_matrix(y_test, y_pred)
    print(cm)
    print(f"F1 score = {f1_score(y_test, y_pred)}")

    y_train_prob = grid_result.predict_proba(X_train)[:, 1]
    y_test_prob = grid_result.predict_proba(X_test)[:, 1]
    y_test_pred = grid_result.predict(X_test)
    
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_test_pred)
    print(cm)
    
    auc_train = roc_auc_score(y_train, y_train_prob)
    auc_val = roc_auc_score(y_test, y_test_prob)
    print(auc_train)
    print(auc_val)
    plot_metric(dataz,grid_result, y_test, y_test_prob, y_test_pred)

    return None

def plot_metric(dataz,model,y_test, y_test_prob, y_test_pred):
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
    dataz.plot(x='weight', ax=ax0)
    # Probabilità
    ax1.plot([0, 1], [0, 1], '--', color='gray') #ideale
    fraction_of_positives, mean_predicted_value = calibration_curve(y_test, y_test_prob, n_bins=10)
    ax1.plot(mean_predicted_value, fraction_of_positives, 's-', color='blue',label=' LightGBM')
    # Matrice di Confusione
    cf = confusion_matrix(y_test, y_test_pred)
    import seaborn as sns
    sns.heatmap(cf, annot=True, cmap='Blues', fmt=".1f",ax=ax2)
    #disp = ConfusionMatrixDisplay(cf, display_labels=['0', '1'])
    #disp.plot(ax=ax2)
    # Roc Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_test_prob, pos_label = 1)
    ax3.plot([0,1], [0,1], linestyle = '--')
    ax3.plot(fpr, tpr, label=f'AUC: {round(roc_auc_score(y_test, y_test_prob)*100, 1)}%')
    ax3.legend(loc='lower right')
    plt.tight_layout(pad=5)
    plt.show()
    return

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

![image](https://user-images.githubusercontent.com/18244055/233640055-52b41c80-1f71-44fd-8e5e-d3237380cd8f.png)

 
Come vedi score e weight hai i valori di f1 per i tre valori del parametro f1 che avevo messo **'scale_pos_weight': [1,2,3]** è stato scelto

```
print(f'Migliore parametro={grid_result.best_params_}')
print(f'Migliore valore del parametro= {grid_result.best_score_}')
```
![image](https://user-images.githubusercontent.com/18244055/233640251-be8f5695-89c9-4a8f-a6e9-9ebad2bf28df.png)

![image](https://user-images.githubusercontent.com/18244055/233640276-d804d1df-b779-4a97-9ae1-d50f6f0ec89a.png)

 
**Permutation Undersampling**

Articolo:https://towardsdatascience.com/anomaly-detection-with-permutation-undersampling-and-time-dependency-5919e7c695d0
github:https://github.com/cerlymarco/MEDIUM_NoteBook/blob/master/Anomaly_Detection_PermutationUndersampling/AnomalyDetectionPermutationUndersampling.ipynb
In Anomaly Detection uno dei problemi più noiosi è affrontare lo squilibrio. Il nostro ruolo di Data Scientist è, nella prima fase, quello di rilevare i modelli responsabili di comportamenti anormali. In secondo luogo, sviluppare modelli ML ad hoc che sovrascrivono lo squilibrio di classe e cercano di restituire i risultati migliori.
Quello che facciamo in questo post è sfruttare lo squilibrio. Attraverso la costruzione di una pipeline intelligente e alcuni trucchi, saremo in grado di aumentare le prestazioni del nostro modello ML.
Nel dettaglio, analizziamo un problema di previsione delle conversioni ma il nostro approccio non è solo specializzato in questo compito. Un problema simile, di classificazione dello squilibrio, può essere il rilevamento delle frodi, la previsione dell'abbandono, la stima della vita residua, il rilevamento della tossicità e così via.
Dobbiamo gestire 48.894 successi su 211.859 non successi (23,07% di successi). Come puoi vedere è un grande problema di squilibrio!
Mi importo le libreire necessarie:

```
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import itertools

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix


Mi costruisco una funzione per il calcolo della matrice di confusione in percentuali
def plot_confusion_matrix(cm, classes, title='Confusion matrix', cmap=plt.cm.Blues):

    cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title, fontsize=25)
    #plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=90, fontsize=15)
    plt.yticks(tick_marks, classes, fontsize=15)

    fmt = '.2f'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black", fontsize = 14)

    plt.ylabel('True label', fontsize=20)
    plt.xlabel('Predicted label', fontsize=20)
```

Adesso mi carico il dataset:

```
### READ DATA ###
df = pd.read_csv('QuoteConversion.csv.zip').drop('QuoteNumber', axis=1).sort_values('Original_Quote_Date')
df['Original_Quote_Date'] = pd.to_datetime(df.Original_Quote_Date)
print(df.shape)
df.head()
```
![image](https://user-images.githubusercontent.com/18244055/233640414-11eeea88-59cb-4e43-9881-44dcd7a692af.png)
 
Vedo graficamente la distribuzione della variabile target

```
### LABEL DISTRIBUTION ###
df.QuoteConversion_Flag.value_counts().plot.pie(figsize=(6,6))
```

![image](https://user-images.githubusercontent.com/18244055/233640550-c9b85aaa-e50b-4ca3-a069-4b0110807ce8.png)

 
Adesso viene fatta una piccola ingegneria delle variabili:

```
### CREATE FUNCTION FOR CATEGORICAL FEATURES ENCODING ###

def encode_cat(df):
    
    cat_col = (df.select_dtypes(include='category').columns.tolist() + 
               df.select_dtypes(include='object').columns.tolist())
    
    for f in cat_col:
        lbl = LabelEncoder()
        lbl.fit(list(df[f].values))
        df[f] = lbl.transform(list(df[f].values))
    
    return df
### ENCODE CATEGORICAL FEATURES AND FILL NAN VALUES ###
df = encode_cat(df)
df = df.fillna(-999)
### GET FEATURES NAMES ###
features = df.columns.tolist()
features.remove('QuoteConversion_Flag')
features.remove('Original_Quote_Date')

len(features)
```

**THE VALIDATION STRATEGY**
A mio avviso, di fronte a problemi di classificazione come questo, la prima cosa da fare è ragionare sulla presenza di dipendenze temporali. Qui la presenza di un pattern temporale è data dalla colonna 'Original_Quote_Date'. Tenere presente le caratteristiche temporali è importante per sviluppare uno schema di validazione solido, che rifletta nel migliore dei modi la realtà; cioè vogliamo sviluppare un modello che sia in grado di prevedere future possibili conversioni. Quindi, il modo migliore per sviluppare una soluzione forte e stabile è dividere i nostri dati in treno/test in base alla "data del preventivo". Detto questo, ho ordinato i dati originali in base al tempo e utilizzo il primo 70% (dal 2013–01–01 al 2014–08–25) come treno e l'ultimo 10% (dal 2015–03–09 al 2015– 05–18) come prova. Non utilizzo deliberatamente il 20% dei dati (dal 25-08-2014 al 09-03-2015) perché voglio creare una fuga di notizie e sono curioso di vedere quanto è buono il nostro modello per le previsioni future.
Con una forte pipeline di validazione, siamo già a buon punto. Quello che vogliamo fare ora è confrontare due diverse architetture. Uno classico, composto da una semplice Regressione Logistica convalidata in modo incrociato e uno più sofisticato, costituito da più Regressioni Logistiche convalidate in modo incrociato, in cui operiamo un downsampling negativo. Campioniamo semplicemente in modo casuale una porzione di voci della classe maggioritaria in modo da renderla uguale a quella di minoranza (conversione).
Vengono in funzione di quanto detto fatti due dataset uno di test e uno di training
```
### TEMPORAL TRAIN TEST SPLITTING ###

X_train = df[df.Original_Quote_Date <= df.Original_Quote_Date.quantile(0.7)].reset_index(drop=True)
y_train = df.QuoteConversion_Flag[df.Original_Quote_Date <= df.Original_Quote_Date.quantile(0.7)].values

X_test = df[df.Original_Quote_Date > df.Original_Quote_Date.quantile(0.9)].reset_index(drop=True)
y_test = df.QuoteConversion_Flag[df.Original_Quote_Date > df.Original_Quote_Date.quantile(0.9)].values
### GET TIME REFERENCE FROM TRAIN ###

Time_train = X_train['Original_Quote_Date'].values
```

**BENCHMARK + STRATIFIEDKFOLD**
Ora abbiamo introdotto tutto ciò di cui abbiamo bisogno, facciamolo funzionare. Non mi concentro così tanto sull'ingegneria delle funzionalità e sulla selezione del modello; Preferisco illustrare un approccio generale personalizzabile in ogni suo aspetto.
Per prima cosa implemento la struttura del nostro modello di base. È composto da uno schema di convalida incrociata in cui, in ogni piega, riduco la dimensione delle funzionalità originali con PCA ai primi 50 componenti e inserisco una LogisticRegression. Provo il criterio StratifiedCrossValidation per la sua capacità di curare lo squilibrio e la possibilità di generalizzare bene sui nostri dati. Allenamento con 5 pieghe Raggiungo una AUC media di 0,837 nelle divisioni out of fold e una AUC finale di 0,773 nel test, risultando in un chiaro overfitting sui dati di allenamento!

```
### INITIALIZE UTILITY OBJECT AND CROSSVALIDATION SCHEMA ###

n_splits = 5

yoof = np.zeros(len(X_train))
pred = np.zeros(len(X_test))
AUC = np.zeros(n_splits)

skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=33)
%%time
### TRAIN MODEL ###

for fold, (in_index, oof_index) in enumerate(skf.split(X_train, y_train)):
    
    print(fold+1, 'FOLD')
    
    scaler = StandardScaler()
    pca = PCA(n_components=50, random_state=42)

    y_in, y_oof = y_train[in_index], y_train[oof_index]
    
    X_in = X_train.loc[in_index, features].copy()
    X_in = scaler.fit_transform(X_in)
    X_in = pca.fit_transform(X_in)
    X_oof = X_train.loc[oof_index, features].copy()
    X_oof = scaler.transform(X_oof)
    X_oof = pca.transform(X_oof)
    
    model = LogisticRegression(C=0.1, solver="lbfgs", max_iter=1000)
    model.fit(X_in, y_in)
    
    yoof[oof_index] = model.predict_proba(X_oof)[:,1]
    pred += model.predict_proba(
        pca.transform(
            scaler.transform(X_test[features])
        ))[:,1]

    print('AUC', roc_auc_score(y_oof, yoof[oof_index]))
    AUC[fold] = roc_auc_score(y_oof, yoof[oof_index])  

    del model; del pca; del scaler
        
pred = pred/n_splits
```
 
![image](https://user-images.githubusercontent.com/18244055/233641331-22204f97-4bff-41f0-b09c-0efcdb49eecf.png)

```
### OOF AUC ###
AUC.mean()

0.8382530861895091
```
```
print(roc_auc_score(y_test, pred))
print(classification_report(y_test, pred>0.5+0))
```

![image](https://user-images.githubusercontent.com/18244055/233641492-1eb541e6-824d-4fc3-b6f8-1a8cbfc4bb59.png)


``` 
cnf_matrix = confusion_matrix(y_test, pred>0.5+0)
plt.figure(figsize=(7,7))
plot_confusion_matrix(cnf_matrix, classes=np.unique(y_train), title="Confusion matrix")
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/233641548-9e755785-0719-4f89-b4a4-8021d9f04ca9.png)
 
Solo il 35% degli uno è stata presa

**PERMUTATION UNDERSAMPLING + KFOLD NO SHUFFLE**
La nostra seconda architettura si basa anche su uno schema di convalida incrociata, in cui opero come prima riduzione della dimensionalità e fit LogisticRegressions. Si differenzia, dal caso precedente, per questi aspetti:
Scelgo una semplice procedura di convalida incrociata di Kfold senza shuffle;
Prima del ciclo di convalida incrociata, riduco il set di dati del treno iniziale sottocampionando la classe di minoranza (la scelta delle voci selezionate è casuale);
Quando l'intera procedura di convalida incrociata è terminata, memorizzo i risultati e ripeto tutto... non sono pazzo, ripeto tutto (per un determinato numero di volte) modificando le voci che costituiscono il campione della classe sottoposta a undersampling, cioè io cambiare il seme di campionamento;
Alla fine, faccio la media di tutti i risultati, ottenuto semi di permutazione e calcolo le prestazioni (anche impilando bene le tute).

```
### INITIALIZE UTILITY OBJECT AND CROSSVALIDATION SCHEMA ###

n_splits = 5

seeds = range(3)
neg_istances = sum(y_train == 1)
pos_istances = sum(y_train == 0)

yoof = np.zeros((neg_istances*2, len(seeds)))
pred = np.zeros((len(X_test), len(seeds)))
AUC = np.zeros(len(seeds))

skf = KFold(n_splits=n_splits, shuffle=False)
%%time
### TRAIN MODEL ###

for s, seed in enumerate(seeds):
    
    train_pos = X_train.loc[y_train == 1, features].copy()
    train_pos['QuoteConversion_Flag'] = [1]*neg_istances
    train_pos['Original_Quote_Date'] = Time_train[y_train == 1]
    train_neg = X_train.loc[y_train == 0, features].copy()
    train_neg['QuoteConversion_Flag'] = [0]*pos_istances
    train_neg['Original_Quote_Date'] = Time_train[y_train == 0]
    train_neg = train_neg.sample(neg_istances, random_state=seed) #int(pos_istances*0.2)
      
    train = pd.concat([train_pos,train_neg]).sort_values('Original_Quote_Date')
    y = train.QuoteConversion_Flag.values
    train = train.drop(['Original_Quote_Date','QuoteConversion_Flag'], axis=1).reset_index(drop=True)
    
    for fold, (in_index, oof_index) in enumerate(skf.split(train, y)):
        
        print(fold+1, 'FOLD --- SEED', seed)
        
        scaler = StandardScaler()
        pca = PCA(n_components=50, random_state=seed)
        
        y_in, y_oof = y[in_index], y[oof_index]
        X_in = train.iloc[in_index, :]
        X_in = scaler.fit_transform(X_in)
        X_in = pca.fit_transform(X_in)
        X_oof = train.iloc[oof_index, :]
        X_oof = scaler.transform(X_oof)
        X_oof = pca.transform(X_oof)
        
        model = LogisticRegression(C=0.1, solver="lbfgs", max_iter=1000)
        model.fit(X_in, y_in)
        
        yoof[oof_index,s] = model.predict_proba(X_oof)[:,1]
        pred[:,s] += model.predict_proba(
                        pca.transform(
                            scaler.transform(X_test[features])
                        ))[:,1]
        
        print('AUC', roc_auc_score(y_oof, yoof[oof_index,s]))
        AUC[s] += roc_auc_score(y_oof, yoof[oof_index,s])  
        
        del model; del pca; del scaler
        
pred = pred/n_splits
AUC = AUC/n_splits
```
![image](https://user-images.githubusercontent.com/18244055/234496380-89e80d1c-4621-4d81-8805-b69b8bee58b2.png)


```
### OOF AUC ###
AUC.mean()
0.8529880692232945
```


```
print(roc_auc_score(y_test, pred.mean(axis=1)))
print(classification_report(y_test, pred.mean(axis=1)>0.5+0))
```

![image](https://user-images.githubusercontent.com/18244055/234496532-b7d41539-e359-41bd-885e-0a8f8d958612.png)
 
```
cnf_matrix = confusion_matrix(y_test, pred.mean(axis=1)>0.5+0)
plt.figure(figsize=(7,7))
plot_confusion_matrix(cnf_matrix, classes=np.unique(y_train), title="Confusion matrix")
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/234496702-d017b5cf-0573-491d-bc65-7281bbc39e78.png)

 
Ciò significa che siamo stati in grado di migliorare le prestazioni e ridurre allo stesso tempo l'overfitting. Questi risultati sono possibili per due ragioni principali:
Abbiamo approfittato della permutazione del downsampling perché abbiamo introdotto un po' di diversità nei nostri dati ogni volta che ho cambiato seed;
Abbiamo scelto uno schema di convalida incrociata più realistico perché i nostri dati seguono uno schema temporale, rendendo il presente (treno) diverso dal futuro (test). K-fold senza shuffle è in grado di riprodurre questa dipendenza in allenamento, riducendo l'overfitting.
Ho impostato su Foundry su esempio Compact :

```
from __future__ import absolute_import, division, print_function, unicode_literals
from foundry_ml import Model, Stage
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV

def k_fold(complete_2019_distinct_df):
    from sklearn.model_selection import train_test_split
    import lightgbm as lgb
    import numpy as np
    import matplotlib.pyplot as plt 
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import KFold, StratifiedKFold
    df = get_schema2(complete_2019_distinct_df).drop('modello_di_riferimento','dt_riferimento','privacy_profilazione')
    
    df = df.toPandas()
    schema = get_schema(df)
    df = df.astype(schema, copy=False)
    y = df['label']
    df = df.drop('label',axis=1)
    print(df.info())

    
    
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=42, stratify = y)
    X_train['label'] = y_train
    X_test['label'] = y_test
    y_train = y_train.values
    y_test = y_test.values
    Time_train = X_train['customer_key'].values
    features = X_train.drop(['customer_key','label'],axis =1).columns.tolist()

    ### INITIALIZE UTILITY OBJECT AND CROSSVALIDATION SCHEMA ###
    n_splits = 3 #numero di Folder
    seeds = range(2) #numero sedd 
    ensemble = [] #qui salvero i modelli
    neg_istances = sum(y_train == 1)
    pos_istances = sum(y_train == 0)
    yoof = np.zeros((neg_istances*2, len(seeds)))
    pred = np.zeros((len(X_test), len(seeds)))
    AUC = np.zeros(len(seeds))
    skf = KFold(n_splits=n_splits, shuffle=False)
    
    for s, seed in enumerate(seeds):
    
        train_pos = X_train.loc[y_train == 1, features].copy()
        train_pos['label'] = [1]*neg_istances
        train_pos['customer_key'] = Time_train[y_train == 1]
        train_neg = X_train.loc[y_train == 0, features].copy()
        train_neg['label'] = [0]*pos_istances
        train_neg['customer_key'] = Time_train[y_train == 0]
        train_neg = train_neg.sample(neg_istances, random_state=seed) #int(pos_istances*0.2)
        
        train = pd.concat([train_pos,train_neg]).sort_values('customer_key')
        y = train.label.values
        train = train.drop(['customer_key','label'], axis=1).reset_index(drop=True)
    
        for fold, (in_index, oof_index) in enumerate(skf.split(train, y)):
            print(fold+1, 'FOLD --- SEED', seed)
     
            y_in, y_oof = y[in_index], y[oof_index]
            X_in = train.iloc[in_index, :]
            X_oof = train.iloc[oof_index, :]
                # specify your configurations as a dict
            params = {
                'boosting_type': 'gbdt',
                'objective': 'binary',
                'class_weight' :'balanced', 
                'metric': ['auc'],
                'num_leaves': 31,
                'learning_rate': 0.05,
                'n_estimators' :99999,
                'feature_fraction': 0.9,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbose': 0,
                'max_cat_to_onehot': 4,
                'lambda_l1': 1,
                'lambda_l2': 1,
                'seed': 100
            }
            #prendo le stesse colonne di X_in
            X_test =X_test[[c for c in X_in.columns]]
            model = lgb.LGBMClassifier()
            model.set_params(**params) 
            model.fit(X_in, y_in,eval_set=[(X_test, y_test)], early_stopping_rounds=100)

            y_train_prob = model.predict_proba(X_in)[:, 1]
            y_train_pred = model.predict(X_in)

            features = X_in.columns.tolist()
  
            y_test_prob = model.predict_proba(X_test)[:, 1]
            y_test_pred = model.predict(X_test)

            from sklearn import metrics
            auc = metrics.roc_auc_score(y_test, y_test_prob)
            print(f'Auc test = {auc}')
            cm = metrics.confusion_matrix(y_test, y_test_pred)
            print(cm)
            print(f"F1 score = {f1_score(y_test, y_test_pred)}")
            ensemble.append(model)
                    
            del model
        
    return None
```

![image](https://user-images.githubusercontent.com/18244055/234496932-f4349478-986f-4bb5-bdea-1a2b280d74d1.png)

 
Funziona però per adesso non so molto ,non so come salvare il modello 


**LightGBM parametri Imbalanced variabile target**
Spesso mi trovo come esempio appena fatto a dover lavorare con variabili target sbilanciata come questo esempio in cui ho:

![image](https://user-images.githubusercontent.com/18244055/234497149-4aba32cd-3816-4d58-a082-621c9c2dbf8e.png)
 
Solo il 7% degli 1.
Ho una serie di possibilità 
* Bilanciare nel modello
* Undersemplare o Oversamplare

**Bilanciare nel modello**
Ho fatto una serie di prove sul modello dei prestiti sul Compact.
La prima cosa vedo la distribuzione della variabile target:

```
def missing(complete_2019_distinct_df):
    df = complete_2019_distinct_df.select("*", F.expr("CASE WHEN label is null THEN '999' ELSE label END as label_"))
    df = df.groupby('label_').agg(F.count('*').alias('n'))
    coun = complete_2019_distinct_df.count()
    print(coun)
    df = df.withColumn('%', (F.col('n')/F.lit(coun))*100)
    return df
```

![image](https://user-images.githubusercontent.com/18244055/234497727-fa0ec7a0-28d5-4f93-83e5-420d8f63291f.png)

 
Come vedi è una variabile fortemente **sbilanciata**, inoltre è un problema di classificazione.Per problemi di Classificazione il parametro objective di LightGBM deve essere impostato a 'binary'.Di default quando il paramtro **objective ='binary'** il modello ottimizza la logloss.


Faccio girare un primo modello di base:
```
    # specify your configurations as a dict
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
    model = lgb.LGBMClassifier()
    model.set_params(**params) 
    model.fit(X_train, y_train,eval_set=(X_test, y_test), early_stopping_rounds=200)

    pred_train = model.predict_proba(X_train)[:, 1]
    pred_val = model.predict_proba(X_test)[:, 1]
    y_train_pred = model.predict(X_test)
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_train_pred)
    print(cm)
```

![image](https://user-images.githubusercontent.com/18244055/234497999-456e68cf-78b5-4ea0-bf62-dc196dbf3538.png)

![image](https://user-images.githubusercontent.com/18244055/234498023-77f2b753-e6a6-48c3-846d-08b7e8659f70.png)

 
 
Come vedi la **logloss** è la metrica di ottimizzazione ed in questo caso in modo corretto diminuisce, inoltre ho printato la matrice di confusione e AUC del train e del test.
Adesso plottiamo le probabiltà su test_set:

```
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
df = base_model_1_1.toPandas()
y_test = df.pop('y')
prob =df.pop('y_hat')
fig, ax = plt.subplots(1, figsize=(12, 6))
plt.plot([0, 1], [0, 1], '--', color='gray') #ideale
fraction_of_positives, mean_predicted_value = calibration_curve(y_test, prob, n_bins=10)
plt.plot(mean_predicted_value, fraction_of_positives, 's-', color='blue',label=' LightGBM')
plt.show()
```

![image](https://user-images.githubusercontent.com/18244055/234498190-6488f621-5e77-45b8-86bd-bf0a56319a30.png)

 
Faccio girare lo stesso modello con la metrica da ottimizzare che è l’AUC.

```
    # specify your configurations as a dict
    params = {
        'boosting_type': 'gbdt',
        'objective': 'binary',
        'metric': ['auc'],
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
    model.fit(X_train, y_train,eval_set=(X_test, y_test), early_stopping_rounds=200)

    pred_train = model.predict_proba(X_train)[:, 1]
    pred_val = model.predict_proba(X_test)[:, 1]
    y_train_pred = model.predict(X_test)
    
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_train_pred)
    print(cm)
```

Come vedi ho messo nei parametri **'metric': ['auc']**.Tenterà di ottimizzare AUC

![image](https://user-images.githubusercontent.com/18244055/234498631-fbd5450f-44c7-4ed5-ade6-f16022d89c72.png)
 
Come vedi ho ottenuto dei risultati molto simili.A tal proposito ho trovato diversi post su internet.
Post: Ridurre al minimo logloss è coerente con la massimizzazione dell'AUC.
Post: Log loss come metrica quando vuoi penalizzare le tue previsioni di probabilità dei tuoi modelli, specialmente quando è coinvolto un set di dati altamente sbilanciato! Quando hai un set di dati sbilanciato coinvolto e vuoi essere molto sicuro delle tue previsioni, utilizza la logloss.
Come fatto prima per questo modello plotto le probabilità del test_set:

```
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
df = base_model_1_1.toPandas()
y_test = df.pop('y')
prob =df.pop('y_hat')
fig, ax = plt.subplots(1, figsize=(12, 6))
plt.plot([0, 1], [0, 1], '--', color='gray') #ideale
    #Regressione Logistica e LightGBm non calibrate
fraction_of_positives, mean_predicted_value = calibration_curve(y_test, prob, n_bins=10)
plt.plot(mean_predicted_value, fraction_of_positives, 's-', color='blue',label=' LightGBM')
plt.show()
```

![image](https://user-images.githubusercontent.com/18244055/234498926-6588c3df-ba5b-44ad-bad1-85d4a37ce77b.png)

 
Anche le probabilità previste sono uguali.
Essendo la variabile target sbilanciata faccio quello che ho fatto prima i due esempi con logloss e auc.
Hai diversi parametri di LightGBM che bilanciano la variabile target
* **is_unbalace: True**
* **sample_pos_weight**
* **class_weight ='balanced'**

Manuel mi ha fatto utilizzare  **class_weight='balanced'**  nella documentazione di LightGBM e nei vari esempi che ho visto class_weight='balanced'   si usa per classificazioni multiclasse.Ho fatto diversi prove in cui ho visto che is_unbalance=True e sample_pos_weight sono la stessa cosa ,ma lo vedremo anche qui con alcuni esempi.

```
 params = {
        'boosting_type': 'gbdt',
        'objective': 'binary',
        'is_balance':True,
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
    model.fit(X_train, y_train,eval_set=(X_test, y_test), early_stopping_rounds=200)
```

ho utilizzato **'is_balance':True**

![image](https://user-images.githubusercontent.com/18244055/234499311-999b177e-fcd5-4857-99dc-022b20cb76f6.png)

Anche qui le cose non cambiano,hai AUC e Matrice identici  all’esempio con la logloss.
Anche la probabilità è uguale

![image](https://user-images.githubusercontent.com/18244055/234499358-527e6d65-e0f7-4e2b-a4e4-22d9c98c4843.png)

 
Adesso faccio esempio con AUC

```
    params = {
        'boosting_type': 'gbdt',
        'objective': 'binary',
        'is_balance':True,
        'metric': ['auc'],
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
    model.fit(X_train, y_train,eval_set=(X_test, y_test), early_stopping_rounds=200)
```
 
![image](https://user-images.githubusercontent.com/18244055/234499473-111a60b0-99ab-4deb-8ae7-ceb1eca830f3.png)


E’ identico al caso di prima dell’AUC senza **'is_balance':True**

![image](https://user-images.githubusercontent.com/18244055/234499558-f611a596-7710-46c9-8c64-48177dcb3e47.png)


Faccio adesso una prova con il metodo suggerito da Manuel **class_weight ='balanced'** anche se nella documentazione dice di utilizzarlo solo per Classificazioni multiclasse sbilanciate.
Con logloss
```
    # specify your configurations as a dict
    params = {
        'boosting_type': 'gbdt',
        'objective': 'binary',
        'class_weight':'balanced', 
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
    model.fit(X_train, y_train,eval_set=(X_test, y_test), early_stopping_rounds=200)
```
![image](https://user-images.githubusercontent.com/18244055/234499855-ba33f697-0339-4823-9460-3272a3a1c77f.png)
 
Ci ha messo tantissimo numero di iterazioni ben 12187, le cose sono molto diverse da prima, Auc del test è più basso però a preso più 1 e più falsi positivi.
Vediamo la probabilità

![image](https://user-images.githubusercontent.com/18244055/234499975-6b76dbbe-f611-4e78-add8-cb50233545ef.png)
 
Anche la probabilità è diversa.
Con metrica AUC adesso
```
    params = {
        'boosting_type': 'gbdt',
        'objective': 'binary',
        'class_weight' :'balanced', 
        'metric': ['auc'],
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
    model.fit(X_train, y_train,eval_set=(X_test, y_test), early_stopping_rounds=200)
```

![image](https://user-images.githubusercontent.com/18244055/234500059-4809b170-79df-4ed8-afe6-8bc4c7d6fca8.png)

 
Qui le cose cambiamo non in termini di AUC ,ma di matrice di coonfusione come vedi becca più 1 ed ha molti più falsi positivi.Rispetto alla logloss ha usato solo 435 iterazioni

![image](https://user-images.githubusercontent.com/18244055/234500270-2a0ac88b-4d93-4687-b653-7f74204c402d.png)

 
Anche la probabilità è diversa rispetto ai casi di prima.
Un caso di utilizzo **sample_pos_weight** lo vediamo dopo  in Imbalanced esempio logloss che cresce
Ho letto n post in cui per dati sbilanciati si consiglia.Post :Il mio suggerimento è di utilizzare il oversampling assegnando alla classe inferiore i pesi più elevati e quindi utilizzare il punteggio F1 per confrontare i risultati:
Per fare questo esempio mi sono costruito una funzione di ottimizzazione customizzata f1.Nella parte LightGBM custom metrics hai la spiegazione di come costruirti funzioni customizzate.Come detto se non viene inserito nulla la funzione di ottimizzazione di base di lightGBM è la logloss per problemi di classificazione. Visto che utilizzo il metodo .fit(di skelarn) la funzione di ottimizzazione f1:

```
def f1(y_true, y_pred):
    y_pred = [1 if x>=.5 else 0 for x in y_pred]
    return '1-F1', 1-f1_score(y_true, y_pred, labels=np.unique(y_pred)), False

```

e per usarla nel codice la devi mettere in due parti:

* **'metric': ['1-F1']**
* **eval_metric=[lambda y_true, y_pred:[f1(y_true, y_pred)]]**

```
# specify your configurations as a dict
    params = {
        'boosting_type': 'gbdt',
        'objective': 'binary',
        'metric': ['1-F1'],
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
    #valuto solo sul train che non è oversamplato
    model.fit(X_train, y_train,eval_set=[(X_test, y_test)], eval_metric=[lambda y_true, y_pred:[f1(y_true, y_pred)]],early_stopping_rounds=100)
```

Inoltre mi sono costruito una funzione che mi restituisce quattro grafici sintetici :

![image](https://user-images.githubusercontent.com/18244055/234500720-1fa9d3d9-c6cb-4826-84b7-7ad16e403d2d.png)
 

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
    lgb.plot_metric(model, metric=’1-F1’, ax=ax0)
    # Probabilità
    ax1.plot([0, 1], [0, 1], ‘—', color=’gray’) #ideale
    fraction_of_positives, mean_predicted_value = calibration_curve(y_test, y_test_prob, n_bins=10)
    ax1.plot(mean_predicted_value, fraction_of_positives, ‘s-‘, color=’blue’,label=’ LightGBM’)
    sns.despine(left=True, bottom=True)
    plt.gca().xaxis.set_ticks_position(‘none’) #tolgo gli assi delle x
    plt.gca().yaxis.set_ticks_position(‘none’) #tolgo gli assi delle y
    plt.gca().legend() #metto la legenda
    plt.title(“Distribuzioni Probabilita Modelli lightGBM”, fontsize=15); pass

    # Matrice di Confusione
    cf = confusion_matrix(y_test, y_test_pred)
    import seaborn as sns
    sns.heatmap(cf, annot=True, cmap=’Blues’, fmt=”.1f”,ax=ax2)
    #disp = ConfusionMatrixDisplay(cf, display_labels=[‘0’, ‘1’])
    #disp.plot(ax=ax2)
    # Roc Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_test_prob, pos_label = 1)
    ax3.plot([0,1], [0,1], linestyle = ‘—')
    ax3.plot(fpr, tpr, label=f’AUC: {round(roc_auc_score(y_test, y_test_prob)*100, 1)}%’)
    ax3.legend(loc=’lower right’)
    plt.tight_layout(pad=5)
    plt.show()
    return
```

Importante :Avendo utilizzato come funzione di ottimizzazione 1-f1 devi mettere qui  lgb.plot_metric(model, metric=’1-F1’, ax=ax0) se utilizzi la logloss metti:
```
lgb.plot_metric(model, metric='binary_logloss', ax=ax0)
```

Per richiamare la funzione 
```
y_test_prob = model.predict_proba(X_test)[:, 1] #probabilità
y_test_pred = model.predict(X_test) #predizione
 
plot_metric(model, y_test, y_test_prob, y_test_pred)
```
model è il modello ed y_test è la variabile target del campione di test.

Per fare Oversampling ho usato la libreria  ![image](https://user-images.githubusercontent.com/18244055/234500977-43554b1b-9131-46c6-be04-2ccaef6be1b0.png)

```
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=42, stratify = y)
from imblearn.over_sampling import RandomOverSampler
ros = RandomOverSampler(random_state=42)
X_train, y_train = ros.fit_resample(X_train, y_train)
from collections import Counter
print('Resampled dataset shape %s' % Counter(y_train))
```
![image](https://user-images.githubusercontent.com/18244055/234501111-4f44a9bc-2680-423d-bf2f-c9903989a541.png)

 
Come vedi adesso hai un numero di 1 pari agli 0 .Non ho oversemplato il test ,perché su questo faccio le verifiche.
Ecco i risultati

![image](https://user-images.githubusercontent.com/18244055/234501205-37ea618f-1065-4bd2-9082-7a08f3346e1e.png)

La prima è la matrice di confusione sul training e la seconda sul test  cosi come glu AUC.Come vedi sul test non ho avuto un miglioramento.
Ecco i grafici riassuntivi:

 
![image](https://user-images.githubusercontent.com/18244055/234501383-bb1f01a7-d79c-491e-86e0-aded8f85334f.png)


Ho fatto una prova con la logloss

```
   # specify your configurations as a dict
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
    model = lgb.LGBMClassifier()
    model.set_params(**params) 
    #valuto solo sul train che non è oversamplato
    model.fit(X_train, y_train,eval_set=[(X_test, y_test)],early_stopping_rounds=100)
```

e nella parte dei grafici ho messo : 

```
lgb.plot_metric(model, metric='binary_logloss', ax=ax0)
```

ecco i risultati:

![image](https://user-images.githubusercontent.com/18244055/234501520-b70f9776-0f38-4698-89f2-fa6c10acc879.png)
 
E’ meno preciso dell F1 ,F1 è andato meglio ,ed ecco i grafici:

![image](https://user-images.githubusercontent.com/18244055/234501671-ec906ea7-4b61-4f8f-ba27-7ad61e2b1b28.png)
 
Ho fatto una prova anche **'class_weight' :'balanced'** che fino ad adesso aveva dato i migliori risultati

```
  # specify your configurations as a dict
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
    #valuto solo sul train che non è oversamplato
    model.fit(X_train, y_train,eval_set=[(X_test, y_test)],early_stopping_rounds=100)
```

Ecco l’output:

![image](https://user-images.githubusercontent.com/18244055/234501791-db88bd51-48f3-421b-99aa-8b5722e757e9.png)
 
Non ha dato un gran risultato in termini di AUC ,Ecco i grafci:

![image](https://user-images.githubusercontent.com/18244055/234504629-fd87407c-13d2-4c55-ae87-b9f20a26f17c.png)
 
Un’ultima prova che potevo fare era con **'class_weight' :'balanced'** e **F1** come metrica.

**Undersemplare** 
Una parte fatta nell’hidden affluent un undersampling degli 0.
Ti devi carcare la libreria, customizzando l’enviroment:
 
![image](https://user-images.githubusercontent.com/18244055/234521867-3a6f2956-17ab-48f8-8fb3-db5b8dcdf94f.png)

```
from imblearn.under_sampling import RandomUnderSampler

def undersampling(train):

    df = train

    X = df
    y = X.pop('TARGET')

    rus = RandomUnderSampler(random_state=42, sampling_strategy=0.5)
    X_rus, y_rus = rus.fit_resample(X, y)
    print('Resampled dataset shape %s' % Counter(y_rus))

    X_imputed_df = pd.DataFrame(X_rus, columns = X.columns).astype(X.dtypes.to_dict())
    y_imputed_df = pd.DataFrame(y_rus, columns = ['TARGET'])

    df = X_imputed_df
    df['TARGET'] = y_imputed_df

    return spark.createDataFrame(df)
```

**Imbalanced esempio logloss che cresce**
Ho fatto un esempio a casa e visto anche una situazione simile riportata su diversi post su Internet.
Su Apple ho lavorato su :

![image](https://user-images.githubusercontent.com/18244055/234522134-695d5a73-94f4-48ec-ae68-5793d8b1d63c.png)

 
la prima cosa vedo la distribuzione della variabile target in Pandas:

```
def summary(x):
    result ={
        'n' : x['default payment next month'].count()
    }
    return pd.Series(result).round(0)

ff = df.groupby(['default payment next month']).apply(summary)
ff["%"] = ff.apply(lambda x:  100*x / x.sum())
ff = ff.reset_index()
print(ff)
```

![image](https://user-images.githubusercontent.com/18244055/234522217-b17b90ee-46d7-49b1-9297-924b826a5a8c.png)
 
è una variabile target sbilanciata.
Adesso faccio alcuni esempio utilizzando i due parametri per il controllo dello sbilanciamento:
* **is_balance = True**
* **sample_pos_weight**
* **class_weight (in questo esempio non lo vedo)**

**Importante**: Il parametro  **objective='binary'** che si utilizza per la classificazione, utilizza come metrica di ottimizzazione di default la logloss.

```
Is_balance = True
 #lightGBm balanced
gbm2 = lgb.LGBMClassifier(
    is_unbalance = True,
    objective='binary',
    num_leaves=24,
    max_depth=3,
    learning_rate=0.1,
    seed=2018,
    colsample_bytree=0.3,
    subsample=0.8,
    n_jobs=-1,
    n_estimators=2000
)
print('fitting...')
gbm2.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)
prob2= gbm2.predict_proba(X_test)[:, 1]
y_pred2 = gbm2.predict(X_test)
```

Non avendo messo nessuna metrica di valutazione, utilizzerà di default la logloss.

**la logloss aumenta invece di diminuire aumenta**

![image](https://user-images.githubusercontent.com/18244055/234522962-08fae0ad-f8c8-4bbc-a319-6847754157ae.png)
 
la matrice di confusione mi da 

```
cm2 = confusion_matrix(y_test, y_pred2)
print(cm2)
```
![image](https://user-images.githubusercontent.com/18244055/234523056-1cdc17c9-ff2a-4b70-a792-0210fc452ea3.png)

 
**Inoltre le probabilità restituite sono tutte minori di  <0.5**

```   
max_value = X_test['probability_lightGBM_balanced'].max()
min_value = X_test['probability_lightGBM_balanced'].min()
print(f'LightGBM  Probabilita lightGBM_balanced: Max probabilita = {max_value} :  Min valore ={min_value}')
```
 
Provo con  **sample_pos_weight**

```
im_check = df['default payment next month'].value_counts()
print(im_check)
print(im_check[1]) # mi da i valori della variabili tearget = 1
print(im_check[0]) # mi da i valori della variabili tearget = 0
```

**sample_pos_weight = numero dei casi negativi/ numero casi positivi**

```
scale_pos_weight = im_check[0]/im_check[1]

#lightGBm balanced
gbm3 = lgb.LGBMClassifier(
    scale_pos_weight = im_check[0]/im_check[1],
    #scale_pos_weight = pos,
    objective='binary',
    num_leaves=24,
    max_depth=3,
    learning_rate=0.1,
    seed=2018,
    colsample_bytree=0.3,
    subsample=0.8,
    n_jobs=-1,
    n_estimators=2000
)

gbm3.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)
prob3= gbm3.predict_proba(X_test)[:, 1]
y_pred3 = gbm3.predict(X_test)
```
![image](https://user-images.githubusercontent.com/18244055/234523863-9177f0f7-a270-4d26-8d0e-2d717277b66b.png)
 
Anche in questo caso la logloss aumenta.La cosa strana sta che le probabilità come prima è sotto lo 0.5
 
![image](https://user-images.githubusercontent.com/18244055/234524100-7cbe426d-3ac0-42e3-8a30-90e13b837156.png)

ed anche la matrice di confusione di conseguenza 

![image](https://user-images.githubusercontent.com/18244055/234526452-a31f4e72-cf17-4667-a228-58113b7cf6e4.png)
 
Una risposta al fenomeno la trovo in questo post https://github.com/Microsoft/LightGBM/issues/925:
Post:Eseguo una classificazione binaria Grid Search CV con sklearn wrapper e le probabilità di previsione del miglior stimatore sono davvero vicine a 0,5 invece che alle due estremità di 0 e 1. Ho usato i seguenti parametri:

```
gbm = lgb.LGBMClassifier(objective='binary', 
                          n_jobs=-1, 
                          is_unbalance=True, 
                          num_threads=8, 
                          two_round=True,
                          bagging_fraction=0.9,
                          bagging_freq=1,
                          boosting_type='gbdt',
                          feature_fraction=0.9,
                          learning_rate=0.01,
                          min_child_samples=10,
                          min_child_weight=5,
                          min_data_in_leaf=20,
                          min_split_gain=0.0,
                          n_estimators=10,
                          num_leaves=21,
                          reg_alpha=0.0,
                          reg_lambda=0.0,
                          subsample=1.0)
```

Come vedi hai **is_unbalanced=True**
Post continua:Credo che sia stato causato da alcuni iperparametri, perché l'uso di uno stimatore arbitrario non mostra risultati simili. per esempio. using gbm2 = lgb.LGBMClassifier(boosting_type='gbdt', num_leaves=31, n_estimators=20, Objective='binary', n_jobs=-1, is_unbalance=True) fornisce l'istogramma della probabilità di previsione come questo, che è quello che mi aspettavo :

![image](https://user-images.githubusercontent.com/18244055/234527868-4f832700-0805-4bd3-bf79-45474a952f76.png)

Il problema però non è  **is_balance_true** e nello stesso  **sample_pos_weight**

Rispsota:Ecco il problema è il leraning_rate e  Stai usando un tasso di apprendimento(learning_rate non troppo basso) di 0,1 questo è un comportamento previsto.
Adesso per entrambi i casi abbasso il learning_rate lo porto a 0.05
Metodo **is_unbalance = True**

```
#lightGBm balanced
gbm2 = lgb.LGBMClassifier(
    is_unbalance = True,
    objective='binary',
    num_leaves=24,
    max_depth=3,
    learning_rate=0.05,
    seed=2018,
    colsample_bytree=0.3,
    subsample=0.8,
    n_jobs=-1,
    n_estimators=2000
)

print('fitting...')
gbm2.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)
prob2= gbm2.predict_proba(X_test)[:, 1]
y_pred2 = gbm2.predict(X_test)
```

Metodo **scale_pos_weight**

```
#lightGBm balanced
gbm3 = lgb.LGBMClassifier(
    scale_pos_weight = im_check[0]/im_check[1],
    #scale_pos_weight = pos,
    objective='binary',
    num_leaves=24,
    max_depth=3,
    learning_rate=0.05,
    seed=2018,
    colsample_bytree=0.3,
    subsample=0.8,
    n_jobs=-1,
    n_estimators=2000
)

print('fitting...')

gbm3.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)
prob3= gbm3.predict_proba(X_test)[:, 1]
y_pred3 = gbm3.predict(X_test)
```

Se vedi adesso per entrambi la log-loss diminuisce:

![image](https://user-images.githubusercontent.com/18244055/234528761-148f02f0-0896-4141-b0c3-17662ea1b5b2.png)

 
Adesso le probabilità sono salite un pò oltre lo 0.50 ma di poco :

![image](https://user-images.githubusercontent.com/18244055/234528795-f10e80df-d34f-4d3f-8b11-bf568c3e4fcc.png)

 
Se vedi sono identiche per **is_balance** e **sample_pos_weight**
Anche la matrice di confusione è uguale:

![image](https://user-images.githubusercontent.com/18244055/234528906-93475139-d056-4f4f-bdea-1b88c56ad5fc.png)

 
Però il modello non è un buon modello, ho provato con altri valori del learning_rate ma non adava bene.
Provato con il metodo di manuel,mettendo **class_weight="balanced"**

```
#lightGBm balanced
gbm3 = lgb.LGBMClassifier(
    class_weight="balanced",
    objective='binary',
    num_leaves=24,
    max_depth=3,
    learning_rate=0.05,
    seed=2018,
    colsample_bytree=0.3,
    subsample=0.8,
    n_jobs=-1,
    n_estimators=2000
)

print('fitting...')

gbm3.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)
prob3= gbm3.predict_proba(X_test)[:, 1]
y_pred3 = gbm3.predict(X_test)
```

Ecco la matrice di confusione

![image](https://user-images.githubusercontent.com/18244055/234529190-0c2e2ca1-220e-464a-9710-966bd5917965.png)

le probabilità sono buone:

![image](https://user-images.githubusercontent.com/18244055/234529229-21d834a5-cb42-4537-9cb4-050fbd4e49be.png)
 
Nota: nella matrice di confusione come puoi vedere hai degli alti falsi positive come hai sui miei modelli Se provo a fare un mobello senza nessun tipo di bilanciamento

```
gbm = lgb.LGBMClassifier(
    objective='binary',
    num_leaves=24,
    max_depth=3,
    learning_rate=0.05,
    seed=2018,
    colsample_bytree=0.3,
    subsample=0.8,
    n_jobs=-1,
    n_estimators=2000
)

print('fitting...')
gbm.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)
prob= gbm.predict_proba(X_test)[:, 1]
y_pred = gbm.predict(X_test)
```
ecco la matrice di confusione:

![image](https://user-images.githubusercontent.com/18244055/234529399-4ac72272-3a16-4be3-a22c-3bd796006e7a.png)
 
e se metto a confronto di due AUC
Di quest’ultimo modello hai come AUC:
 
![image](https://user-images.githubusercontent.com/18244055/234529612-3ba62ed5-619e-4b37-b099-bbde62a9e8e3.png)

Del modello con class_weight="balanced" è  ![image](https://user-images.githubusercontent.com/18244055/234529694-3a697d73-5650-41d7-9d83-a83b1229115f.png) più alto.

Ho visto però qui devo capire che is_balance e sample_pos_weight sono usati in lightGBM quando ho un dataset sbilanciato ,devo capire come migliorare.Importante le metriche AUC e le altre sono influenzate dal fatto che la variabile target è sbilanciata.
Quello che devi fare è cambiare la funzione di perdita da binary-log-loss a auc.Per eliminare questa funzione devi mettere nei parametri. Cosi togli al binary-log loss

**metrics ='auc'**

Faccio i due esempi 
* **is_balance = True**
* **sample_pos_weight**

```
print("Accuracy Modello Base", accuracy_score(y_test, y_pred))
#lightGBm balanced
gbm2 = lgb.LGBMClassifier(
    is_unbalance = True,
    objective='binary',
    num_leaves=24,
    max_depth=3,
    learning_rate=0.05,
    seed=2018,
    colsample_bytree=0.3,
    subsample=0.8,
    n_jobs=-1,
    n_estimators=2000,
    metrics ='auc'
)

print('fitting...')
gbm2.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)
prob2= gbm2.predict_proba(X_test)[:, 1]
y_pred2 = gbm2.predict(X_test)

print("Accuracy Modello is_balanced", accuracy_score(y_test, y_pred2))

#lightGBm balanced
gbm3 = lgb.LGBMClassifier(
    scale_pos_weight = im_check[0]/im_check[1],
    #scale_pos_weight = pos,
    #class_weight="balanced",
    objective='binary',
    num_leaves=24,
    max_depth=3,
    learning_rate=0.05,
    seed=2018,
    colsample_bytree=0.3,
    subsample=0.8,
    n_jobs=-1,
    n_estimators=2000,
    metrics ='auc'
)

print('fitting...')

gbm3.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)
prob3= gbm3.predict_proba(X_test)[:, 1]
y_pred3 = gbm3.predict(X_test)
```

se vedi adesso I log non hai più binary-log-loss 

![image](https://user-images.githubusercontent.com/18244055/234530222-d5763858-c2c7-42d8-961c-4d77b8e963ed.png)

Ecco le due matrici di confusione e AUC
![image](https://user-images.githubusercontent.com/18244055/234530651-31b592ae-f57a-4b44-b6e8-e6f6483102b1.png)
 
come vedi sono identici in più le probabilità adesso sono buone

![image](https://user-images.githubusercontent.com/18244055/234530608-a6fa9fc6-23a2-4e5b-babe-d6bba36a38d6.png)

vanno da 0.05 a 0.95
Quando ho usato class_weight="balanced" avevo ottentu come Matrice di confusione ed Auc
 
Una differenza per ottenere questi risultati non ho dovuto con **class_weight="balanced"** cambiare metrica auc al posto di **binary-log-loss**.
Plotto le probabilita di un modello di base uno con  **is_unbalance = True**  e uno con  **class_weight="balanced"**,non uso **sample_pos_weight** perché è uguale, ottieni stessi risultati di **is_unbalance = True**

```
#lightGBm base
gbm = lgb.LGBMClassifier(
    objective='binary',
    num_leaves=24,
    max_depth=3,
    learning_rate=0.05,
    seed=2018,
    colsample_bytree=0.3,
    subsample=0.8,
    n_jobs=-1,
    n_estimators=2000,
    metrics ='auc'
)

print('fitting...')
gbm.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)
prob= gbm.predict_proba(X_test)[:, 1]
y_pred = gbm.predict(X_test)

print("Accuracy Modello Base", accuracy_score(y_test, y_pred))
#lightGBm balanced
gbm2 = lgb.LGBMClassifier(
    is_unbalance = True,
    objective='binary',
    num_leaves=24,
    max_depth=3,
    learning_rate=0.05,
    seed=2018,
    colsample_bytree=0.3,
    subsample=0.8,
    n_jobs=-1,
    n_estimators=2000,
    metrics ='auc'
)

print('fitting...')
gbm2.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)
prob2= gbm2.predict_proba(X_test)[:, 1]
y_pred2 = gbm2.predict(X_test)

print("Accuracy Modello is_balanced", accuracy_score(y_test, y_pred2))

#lightGBm balanced
gbm3 = lgb.LGBMClassifier(
    #scale_pos_weight = im_check[0]/im_check[1],
    #scale_pos_weight = pos,
    class_weight="balanced",
    objective='binary',
    num_leaves=24,
    max_depth=3,
    learning_rate=0.05,
    seed=2018,
    colsample_bytree=0.3,
    subsample=0.8,
    n_jobs=-1,
    n_estimators=2000,
    #metrics ='auc'
)

print('fitting...')

gbm3.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)
prob3= gbm3.predict_proba(X_test)[:, 1]
y_pred3 = gbm3.predict(X_test)

print("Accuracy Modello is_balanced", accuracy_score(y_test, y_pred3))
```

Adesso plotto le probabilità

```
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
fig, ax = plt.subplots(1, figsize=(12, 6))
plt.plot([0, 1], [0, 1], '--', color='gray') #ideale
#Regressione Logistica e LightGBm non calibrate
fraction_of_positives, mean_predicted_value = calibration_curve(y_test, prob, n_bins=10)
plt.plot(mean_predicted_value, fraction_of_positives, 's-', color='red',label=' LightGBM')
fraction_of_positives, mean_predicted_value = calibration_curve(y_test, prob2, n_bins=10)
plt.plot(mean_predicted_value, fraction_of_positives, 's-', color='olive',label=' LightGBM is is balance=True’ )
fraction_of_positives, mean_predicted_value = calibration_curve(y_test, prob3, n_bins=10)
plt.plot(mean_predicted_value, fraction_of_positives, 's-', color='blue',label=' LightGBM class_weight' )
```
![image](https://user-images.githubusercontent.com/18244055/234531049-2d611a14-bf2d-4ceb-92c9-9bdf0b9a3c60.png)

 
La base sembra la migliore però come vedi **is_balance_True** e **class_weight** sono simili.Fai delle prove ma nel caso di classi sbilanciate usa  is_balance_True.Adesso per avere una probabilità migliore puoi usare delle trasformazioni.

# Calibrazone Probabilità

Questo documento lo devi vedere tutto:

* Calibrazione delle Probabilità di Modelli Boosting
* Calibrazione delle Probabilità se nel training set hai fatto un undersamplig o oversampling
* Calibrazione della probabilità per classi sbilanciate.
* Calibrazione Probabilità Renzo sui Prestiti
* Calibrazione di Platt
* Calibrate Probabilities for Imbalanced Classification


## Calibrazione delle Probabilità di Modelli Boosting

Un modello Boosting non restituisce delle probabilità vedremo come trasformare l’output delle probabilità restituita in probabilità vera.

Mi sono creato il seguente esempio in :

 

 

Ho l’esempio del modello di Compact.

La prima cosa da fare è vedere l’incidenza della variabile Target:


df = SplitTrainTest.agg(F.mean('label_2m').alias('snap_ratio'))


 

Hai un’incidenza dell’ 8%.









Adesso treno il modello e lo applico e mi plotto la probabilità che mi restituisce il modello


from sklearn.metrics import confusion_matrix,accuracy_score, roc_curve, auc
import matplotlib.pyplot as plt 
import numpy as np 
import matplotlib.lines as mlines

def unnamed_2( SplitTrainTest, model):
    models = model[0].model
    df =SplitTrainTest.filter(F.col('train') == 0).drop('train')
    LABEL ='label_2m'
    testData = df.toPandas().set_index('customer_key')
    schema = get_schema(testData)
    df_test = testData.astype(schema, copy=False)
    X_test = df_test
    y_test = X_test.pop(LABEL)
    lgbm_prob = models.predict_proba(X_test)[:, 1]
    probs = lgbm_prob
    from sklearn.calibration import calibration_curve
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=100)
    plt.plot(prob_true, prob_pred, marker='o', linewidth=1, label='lr')
    line = mlines.Line2D([0, 1], [0, 1], color='black')
    transform = ax.transAxes
    line.set_transform(transform)
    ax.add_line(line)
    fig.suptitle('Calibration plot for Telecom data')
    ax.set_xlabel('Predicted probability')
    ax.set_ylabel('True probability in each bin')
    plt.legend(); plt.show()
    df_test['y_true'] = lgbm_prob
    df_test['label'] = y_test 
    df = df_test[['y_true', 'label' ]]
    return spark.createDataFrame(df)

def get_schema(df):
    schema = df.dtypes.apply(lambda x: x.name).to_dict()
    dct2 = {}
    for c, t in schema.items():
        if t == 'object':
            dct2[c] = 'category'
        else:
            dct2[c] = t
    return dct2


 

Come vedi ha una forma strana



Adesso mi calcolo la probabilità media data dal modello verso l’incidenza vera:


df = unnamed_2.agg(F.mean('label').alias('means_label'), 
                        F.mean('y_true').alias('y_true'))


 

Come vedi ho un’incidenza del 44% ,quando effettivamente il fenomeno ha un’incidenza del 8%.

Applico una calibrazione isotomica(hai diversi tipi di calibrazione) della probabilità del modello 


from sklearn.metrics import confusion_matrix,accuracy_score, roc_curve, auc
import matplotlib.pyplot as plt 
import numpy as np 
import matplotlib.lines as mlines
from sklearn.isotonic import    IsotonicRegression as IR
from sklearn.calibration import calibration_curve

def unnamed_2_1( SplitTrainTest, model):
    models = model[0].model
    df =SplitTrainTest.filter(F.col('train') == 0).drop('train')
    LABEL ='label_2m'
    #mpl.style.use('seaborn') #in questo modo il grafico ha lo stile seaborn

    testData = df.toPandas().set_index('customer_key')
    schema = get_schema(testData)
    df_test = testData.astype(schema, copy=False)
    X_test = df_test
    y_test = X_test.pop(LABEL)
    lgbm_prob = models.predict_proba(X_test)[:, 1]

    ir = IR( out_of_bounds = 'clip' )
    ir.fit( lgbm_prob, y_test )
    p_calib = ir.transform( lgbm_prob)
    # plot calibrazione
    calib(y_test, p_calib, 1000, "Plot Unc. Prob.")
    plt.show()
    df_test['y_true'] = lgbm_prob
    df_test['y_true_calibr'] = p_calib
    df_test['label'] = y_test 
    df_test_last = df_test[['y_true','y_true_calibr','label']]

   
    return spark.createDataFrame(df_test_last.reset_index())
    
import matplotlib.pyplot as plt
from matplotlib import pyplot
def calib(y, x, nb, tit_cal):

     fig, ax = pyplot.subplots()
     # reference line, legends, and axis labels
     line = mlines.Line2D([0, 1], [0, 1], color='black')
     transform = ax.transAxes
     line.set_transform(transform)
     ax.add_line(line)
     fig.suptitle(tit_cal)
     ax.set_xlabel('Predicted probability')
     ax.set_ylabel('True probability in each bin')

     obs, pred=calibration_curve(y,x, normalize=False, n_bins=nb)
     pyplot.plot(pred, obs, linewidth=0, marker='.')
     pyplot.show()
     pyplot.legend()


 

Come vedi la probabilità adesso la probabilità è sulla retta ottimale.

Ecco l’output:

 

Se adesso vedo incidenza della probabilità:


df = unnamed_2_1.agg(F.mean('label').alias('means_label'), 
                        F.mean('y_true').alias('y_true'), 
                        F.mean('y_true_calibr').alias('y_true_calibr'))



 

Come vedi adesso l’incidenza della probabilità calibrata è uguale a quella della variabile target.

Adesso devi usare y_true non la probabilità calibrata per definire i percentili,mentre la probabilità calibrata per calcolara le probabilità medie dei percentili.



df = unnamed_2_1.select('*', (F.percent_rank().over(Window.partitionBy().orderBy(F.col('y_true')))).alias('percent_rank'))\
    .withColumn('percentile', (F.col('percent_rank')*100).cast('integer'))\
    .withColumn('percentile', F.when(F.col('percentile') == 100, F.lit(99)).otherwise(F.col('percentile')))\
    .groupby('percentile').agg(F.mean('y_true').alias('y_true'),F.mean('y_true_calibr').alias('prob_media'),F.mean('label').alias('label'))




 

Come vedi le probabilità calibrate medie e le probabilità vere sono molto simili,mentre quella di output è completamente diversa.

Puoi dire che il 99 percentile ha una probabilità media del 35%,cioè becco 35 clienti su cento che fanno il prestito.Se ti chiedono le probabilità per percentili sono queste.





























Calibrazione delle Probabilità se nel training set hai fatto un undersamplig o oversampling

Mi sono creato il seguente esempio in :

 

 

La prima cosa che faccio è vedere incidenza variabile target:


df = rownull.agg(F.count("*").alias('n'),F.mean('label').alias('snap_ratio'))


 

Come vedi incidenza è bassa 0,02%. Faccio un undersampling ,mantengo tutti gli 1 e riduco gli zeri:


trainingData = df.sampleBy('label', fractions={0: 0.015, 1: 1}, seed=0) 


Ho preso solo 1,5% degli 0 e tutti gli 1.Ecco la nuova incidenza della variabile Target

 
Quasi lo 0,2%.
Adesso treno il modello sul dataset undersampling e lo applico al dataset iniziale con 700K di record e mi plotto la probabilità che mi restituisce il modello:


from sklearn.metrics import confusion_matrix,accuracy_score, roc_curve, auc
import matplotlib.pyplot as plt 
import numpy as np 
import matplotlib.lines as mlines

def prob( rownull, model_1):
    models = model_1[0].model
    df = splitting.drop(*['gruppo_test','relation_account'])
    df = cast_decimal_to_double(df)
    LABEL ='label'
    testData = df.toPandas()
    schema = get_schema(testData)
    df_test = testData.astype(schema, copy=False)
    X_test = df_test
    y_test = X_test.pop(LABEL)
    lgbm_prob = models.predict_proba(X_test)[:, 1]
    probs = lgbm_prob
    from sklearn.calibration import calibration_curve
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=100)
    plt.plot(prob_true, prob_pred, marker='o', linewidth=1, label='lr')
    line = mlines.Line2D([0, 1], [0, 1], color='black')
    transform = ax.transAxes
    line.set_transform(transform)
    ax.add_line(line)
    fig.suptitle('Probability output model')
    ax.set_xlabel('Predicted probability')
    ax.set_ylabel('True probability in each bin')
    plt.legend(); plt.show()
    df_test['y_true'] = lgbm_prob
    df_test['label'] = y_test 
    df = df_test[['y_true', 'label' ]]
    return spark.createDataFrame(df)

 

Come vedi ha una forma strana.Adesso mi calcolo la probabilità media data dal modello 


df = prob.agg(F.mean('y_true').alias('y_true'))


 

Il 23%.
La prima cosa che devo fare è ricalibare la probabilità in funzione dell’undersampling che ho fatto:


def correzione(prob, incidenza_2):
    from pyspark.sql.functions import pandas_udf, PandasUDFType
    from pyspark.sql.types import StructType, StructField, FloatType

    beta = incidenza_2.select('snap_ratio').collect()[0][0]

    df = prob.withColumn('partition_id', F.spark_partition_id())
    schema = StructType(
        df.schema.fields +
        [
            StructField('lgb_proba_cali', FloatType(), True)
        ]
    )
    @pandas_udf(schema, PandasUDFType.GROUPED_MAP)
    def proba(group):
        group['lgb_proba_cali'] = group['y_true'].apply(lambda x: beta * x/((beta-1) * x + 1))
        return group

    df = df.groupby('partition_id').apply(proba)
    return df



beta è il valore iniziale dell’incidenza della variabile target:

 

Come prima mi sono fatto restituire per ogni record la probabilità corretta:


 

Se faccio la media della 'lgb_proba_cali'

 

È più bassa della probabilità vera ,







Adesso Applico la calibrazione isotomica


from sklearn.metrics import confusion_matrix,accuracy_score, roc_curve, auc
import matplotlib.pyplot as plt 
import numpy as np 
import matplotlib.lines as mlines
from sklearn.isotonic import    IsotonicRegression as IR
from sklearn.calibration import calibration_curve

def unnamed_2_1_1( correzione):
    LABEL ='label'
    df = correzione.toPandas()
    y_test = df.pop(LABEL)
    lgbm_prob = df.pop('lgb_proba_cali')
    ir = IR( out_of_bounds = 'clip' )
    ir.fit( lgbm_prob, y_test )
    p_calib = ir.transform( lgbm_prob)
    # plot calibrazione
    calib(y_test, p_calib, 1000, "Plot Probability calibrated")
    plt.show()
    df['y_true'] = lgbm_prob
    df['y_true_calibr'] = p_calib
    df['label'] = y_test 
    df_test_last = df[['y_true','y_true_calibr','label']]


Se guardi il grafico 

 

Non è perfettamente sulla riga ottimale. Ma se cacolo l’incidenza:


df = unnamed_2_1_1.agg(F.mean('label').alias('means_label'), 
                        F.mean('y_true').alias('y_true'), 
                        F.mean('y_true_calibr').alias('y_true_calibr'))


 

Come vedi è uguale.
Calibrazione della probabilità per classi sbilanciate.

Sfortunatamente, le probabilità simili alle probabilità previsti da molti modelli non sono calibrate. Ciò significa che potrebbero essere troppo sicuri in alcuni casi e poco sicuri in altri casi. Peggio ancora, la distribuzione di classi fortemente asimmetrica presente nei compiti di classificazione sbilanciati può comportare una distorsione ancora maggiore nelle probabilità previste poiché favoriscono eccessivamente la previsione della classe maggioritaria.

Ha questo indirozzo ho trovato delle slide molto utili https://amueller.github.io/COMS4995-s20/slides/


 <<<<<<<<<<<<<<<<<<<<<<

Quello che mi interessa e aml-10-calibration-imbalanced-data

Applico per prima una Regressione Logistica ad un dataset fortemente sbilanciato


from sklearn.linear_model import LogisticRegressionCV
lr = LogisticRegressionCV().fit(X_train, y_train)


La convalida incrociata viene utilizzata per scalare le probabilità previste dal modello, impostate tramite l'argomento "cv". Ciò significa che il modello è adatto al set di addestramento e calibrato sul set di test, e questo processo viene ripetuto k volte per le k volte in cui le probabilità previste vengono mediate tra i run.

L'impostazione dell'argomento "cv" dipende dalla quantità di dati disponibili, sebbene sia possibile utilizzare valori come 3 o 5. È importante sottolineare che la divisione è stratificata, il che è importante quando si utilizza la calibrazione delle probabilità su set di dati sbilanciati che spesso hanno pochissimi esempi di classe positiva. 

I grafici xhe vedi sotto si trovano qui:
https://amueller.github.io/aml/04-model-evaluation/11-calibration.html



from sklearn.calibration import calibration_curve
probs = lr.predict_proba(X_test)[:, 1]
prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=5)
print(prob_true)
print(prob_pred)
[ 0.2    0.303  0.458  0.709  0.934]
[ 0.138  0.306  0.498  0.701  0.926]


Influenza del numero di bins n_bins


fig, axes = plt.subplots(1, 3, figsize=(16, 6))
for ax, n_bins in zip(axes, [5, 20, 50]):
    plot_calibration_curve(y_test, probs, n_bins=n_bins, ax=ax)
    ax.set_title("n_bins={}".format(n_bins))



 

Calibrazione di una Random Forest

from sklearn.calibration import CalibratedClassifierCV
X_train_sub, X_val, y_train_sub, y_val = train_test_split(X_train, y_train,
                                                          stratify=y_train, random_state=0)
rf = RandomForestClassifier().fit(X_train_sub, y_train_sub)
scores = rf.predict_proba(X_test)[:, 1]
plot_calibration_curve(y_test, scores, n_bins=20)







applico le calibrazioni sigmoide e isotomic

cal_rf = CalibratedClassifierCV(rf, cv="prefit", method='sigmoid')
cal_rf.fit(X_val, y_val)
scores_sigm = cal_rf.predict_proba(X_test)[:, 1]
cal_rf_iso = CalibratedClassifierCV(rf, cv="prefit", method='isotonic')
cal_rf_iso.fit(X_val, y_val)
scores_iso = cal_rf_iso.predict_proba(X_test)[:, 1]

non so cos’è cv=’prefit’
 
Adesso applico  senza cv=’prefit’


cal_rf_iso_cv = CalibratedClassifierCV(rf, method='isotonic')
cal_rf_iso_cv.fit(X_train, y_train)
scores_iso_cv = cal_rf_iso_cv.predict_proba(X_test)[:, 1]



 

Capisci come si fanno questi grafici


Il modo più comune per controllare la calibrazione del modello è creare un grafico di calibrazione. Tali grafici mostrano qualsiasi potenziale discrepanza tra le probabilità previste dal modello e le probabilità osservate nei dati. Per modelli perfettamente calibrati, dovremmo osservare una retta corrispondente alla funzione identità: le probabilità stimate sono sempre le stesse di quelle reali. Migliore è la calibrazione, più la curva del tracciato è vicina a questa linea retta.
Il grafico viene creato prelevando in primo luogo un set di campioni di dati (idealmente uno separato dai set di addestramento e test) e ottenendo le previsioni del classificatore per esso. Le probabilità risultanti vengono quindi divise in più bin (il numero di bin è spesso 10) che rappresentano gli intervalli di possibili risultati (ad esempio [0-0,1), [0,1-0,2) ecc.). Per ogni contenitore viene calcolata la percentuale di campioni positivi. Con un modello perfettamente calibrato, ci aspettiamo che la percentuale corrisponda al centro del bin, ad esempio, per bin [0,9, 1,0] ci aspettiamo che il 95% dei campioni sia positivo.
Diamo un'occhiata a un grafico di esempio per un modello di foresta casuale:
 

Questa particolare forma a S della curva di calibrazione è piuttosto comune per alcuni modelli: significa che il classificatore sovrastima quando prevede probabilità basse e sottostima quando prevede quelle alte. Ad esempio, dal grafico sopra possiamo vedere che, per i campioni per i quali il modello prevedeva che la possibilità di essere positivi fosse intorno al 30%, solo il 10% di essi era effettivamente positivo. Al contrario, quasi tutti i campioni con previsioni del 90% sono risultati positivi. La linea diagonale tratteggiata rappresenta un modello perfettamente calibrato.

Quando si stima la calibrazione del modello, non è necessario fare affidamento solo sulle informazioni visive. La calibrazione può essere misurata utilizzando il punteggio Brier, di cui puoi leggere qui. In sostanza, ha la stessa formula dell'errore quadratico medio, ma viene utilizzato nel contesto del confronto delle previsioni di probabilità con i risultati effettivi osservati di alcuni eventi. Il punteggio Brier assume valori da 0 a 1 (più basso è, meglio è) con 0 che significa calibrazione perfetta con probabilità previste che corrispondono perfettamente alle osservazioni.
https://wttech.blog/blog/2021/a-guide-to-model-calibration/

Nel trainin set ho il  36,92%, del  test è del 16,5%.
def recalibrate_prediction(pred, train_pos_ratio=0.3692, test_pos_ratio=0.165):
    a = test_pos_ratio / train_pos_ratio
    b = (1 - test_pos_ratio) / (1 - train_pos_ratio)
    return a * pred / (a * pred + b * (1 - pred))
df_submission['is_duplicate'] = df_submission['is_duplicate'].map(recalibrate_prediction)

Qui hai una libreria per la calibtrazione:
https://pythonrepo.com/repo/uncertainty-toolbox-uncertainty-toolbox-python-deep-learning
Prediction & Calibration Techniques to Optimize Performance of Machine Learning Models
https://towardsdatascience.com/calibration-techniques-of-machine-learning-models-d4f1a9c7a9cf
Calibrazione è una tecnica di post-elaborazione per migliorare la distribuzione degli errori di un modello predittivo.
La valutazione dei modelli di machine learning (ML) è un passaggio cruciale prima della distribuzione. Pertanto, è essenziale passare attraverso un'analisi comportamentale di un modello ML. In molte applicazioni della vita reale, oltre all'errore medio del modello, è anche importante sapere come viene distribuito questo errore e quanto bene vengono effettuate le stime di probabilità. In base alla mia esperienza, molte tecniche ML attuali sono buone nei risultati complessivi ma hanno una cattiva valutazione della distribuzione dell'errore. Discuterò le tecniche di calibrazione comuni e le misure di calibrazione utilizzando la classificazione.
Dal contesto scientifico, l'obiettivo principale dei metodi ML è costruire un'ipotesi (modello) da un dato set di dati. Dopo il processo di apprendimento, la qualità dell'ipotesi deve essere valutata nel modo più preciso possibile.
Le misure comuni sono l'accuratezza (l'inverso dell'errore), la misura f o la media macro per il modello basato sulla classificazione. Nella classificazione probabilistica, oltre alla percentuale di istanze correttamente classificate, vengono utilizzate altre misure come logloss, errore quadratico medio (MSE) (o punteggio di Brier) o area sotto la curva ROC (AUROC). Se le uscite non sono binarie ma sono numeri mobili compresi tra 0 e 1, i punteggi possono essere utilizzati per la classifica. Ma i numeri fluttuanti tra 0 e 1 portano a probabilità, e come facciamo a sapere se possiamo fidarci di loro come probabilità?
Perché abbiamo bisogno del classificatore calibrata:
Vogliamo un buon classificatore per identificare tra veri positivi e veri negativi. Tratteremo qui i dati dei clienti delle telecomunicazioni; quindi nell'analisi "Churn" ci aspetteremmo che il classificatore attivi un flag tra "Churn" e "NoChurn", che ci consente di calibrare la sensibilità di questo modello regolando la soglia. Ciò significa che, se il classificatore è in grado di rilevare il 90% di possibilità di "abbandono", le aziende dovrebbero vederlo come una vera etichetta. Inoltre, la maggior parte dei dati relativi alla classificazione è fortemente sbilanciata laddove il numero di "Churn" è molto inferiore a "NoChurn". Quindi, potremmo voler ricampionare i dati per bilanciarli, e in questo modo potremmo indurre qualche distorsione al nostro modello rendendolo troppo aggressivo.
Binary Classification
Quando abbiamo a che fare con due problemi di classificazione delle classi possiamo sempre etichettare una classe come positiva e l'altra come classe negativa. Il test set è composto da P positivi e N esempi negativi. Un classificatore assegna una classe a ciascuno di essi, ma alcuni dei compiti sono sbagliati. Per valutare i risultati della classificazione contiamo il numero di veri positivi (TP), veri negativi (TN), falsi positivi (FP) (in realtà negativi, ma classificati come positivi) e falsi negativi (FN) (in realtà positivi, ma classificati come negativi ) esempi. Tieni conto:
 
Il classificatore ha assegnato gli esempi TP + FP alla classe positiva e gli esempi TN + FN alla classe negativa. Definiamo alcune misure ben note e ampiamente utilizzate:
 
Precision e Accuracy sono spesso utilizzate per misurare la qualità di classificazione dei classificatori binari. Si possono definire anche diverse altre misure utilizzate per scopi speciali. Li descriviamo nelle sezioni seguenti
Probabilistic classifiers:
Un classificatore probabilistico è una funzione f : X → [0, 1] che mappa ogni esempio x su un numero reale f(x). Normalmente si seleziona una soglia t per la quale gli esempi in cui f(x) ≥ t sono considerati positivi e gli altri sono considerati negativi. Ciò implica che ogni coppia di classificatore probabilistico e soglia t definisce un classificatore binario. Le misure definite nel paragrafo precedente possono quindi essere utilizzate anche per i classificatori probabilistici, ma sono sempre una funzione della soglia t. Si noti che TP(t) e FP(t) sono sempre funzioni discendenti monotone. Per un insieme di esempi finito, sono graduali, non continui. Variando t otteniamo una famiglia di classificatori binari.
Logistic Regression
L'utilizzo dell'algoritmo ML e della variabile dipendente qui churn 1 o churn 0 è categorico. Il modello addestrato può essere utilizzato per prevedere se un cliente ha abbandonato o meno sul set di dati di test. I risultati vengono salvati in "prediction_test" e successivamente il punteggio di precisione viene misurato e stampato.
lr_model = LogisticRegression(solver='lbfgs').fit(X_train, y_train)
lr_prediction = lr_model.predict_proba(X_test)
prediction_test = lr_model.predict(X_test)
lr_pred = lr_model.predict(X_test)
print(classification_report(y_test, prediction_test))


 
•	Su 557 punti della prima classe (NoChurn) il modello è riuscito ad identificare correttamente 502
•	Su 147 punti nella classe 1, il modello ne prevedeva 77 correttamente
•	Su 704 totali, il modello ne prevedeva 579 correttamente.

 
L’accuracy è dell'82% (precisamente 82,24%). Tuttavia, potrebbe non essere la misura giusta considerando che i dati sono distorti e la classe target non è bilanciata. Quindi, esaminiamo la  Precision, Recall, F-score.
La matrice di confusione mostra chiaramente le prestazioni del modello suddivise in veri positivi, veri negativi, falsi positivi e falsi negativi.
•	La precision è la capacità di un classificatore di non etichettare un'istanza positiva che in realtà è negativa. Per ogni classe, è definito come il rapporto tra i veri positivi e la somma di veri e falsi positivi.
•	La recall è la capacità di un classificatore di trovare tutte le istanze positive. Per ogni classe, è definito come il rapporto tra i veri positivi e la somma dei veri positivi e dei falsi negativi.
•	F1-score è una media armonica ponderata di precisione e richiamo tale che il punteggio migliore è 1,0 e il peggiore è 0,0.
y_scores=lr_prediction
prec, rec, tre = precision_recall_curve(y_test, y_scores[:,1], )
def plot_prec_recall_vs_tresh(precisions, recalls, thresholds):
 fig, ax = plt.subplots(figsize=(10,6))
 plt.plot(thresholds, precisions[:-1], “r — “, label=”Precisions”)
 plt.plot(thresholds, recalls[:-1], “#424242”, label=”Recalls”)
 plt.ylabel(“Level of Precision and Recall”, fontsize=12)
 plt.title(“Precision and Recall Scores as a function of the decision threshold”, fontsize=12)
 plt.xlabel(‘Thresholds’, fontsize=12)
 plt.legend(loc=”best”, fontsize=12)
 plt.ylim([0,1])
 plt.axvline(x=0.47, linewidth=3, color=”#0B3861")
 
plot_prec_recall_vs_tresh(prec, rec, tre)
plt.show()
 
La precision (58%) e il recall (52%) per le previsioni nella classe positiva ("Churn") sono relativamente basse. L'area sopra il punto di intersezione è l'area di buone prestazioni. L'altra area sottostante è l'area di scarso rendimento. In linea di principio, questo tipo di calibrazione potrebbe produrre più errori. Infatti, di solito è il caso in cui si vuole ottenere un modello utile per problemi con distribuzione di classi molto sbilanciata, cioè la classe minoritaria ha pochissimi esempi.


AUROC curve:
Un modo più visivo per misurare le prestazioni di un classificatore binario è l'area sotto la curva della caratteristica operativa del ricevitore (AUROC). Racconta quanto il modello è in grado di distinguere tra Churn e NoChurn.

lr_prediction = lr_model.predict_proba(X_test)
skplt.metrics.plot_roc(y_test, lr_prediction)


 
La media macro calcola la metrica in modo indipendente per ciascuna classe e quindi prende la media (quindi trattando tutte le classi allo stesso modo), mentre una media micro aggrega i contributi di tutte le classi per calcolare la metrica media. Se vogliamo sapere come si comporta complessivamente il sistema in tutti i set di dati, consideriamo la macro media. Non dovremmo prendere alcuna decisione specifica con questa media. D'altra parte, la micro-media è una misura utile quando il nostro set di dati varia in termini di dimensioni.
Quindi, vediamo qui che le curve ROC non mostrano esplicitamente la differenza tra casi bilanciati e sbilanciati. Inoltre, i punteggi AUROC sono inadeguati per valutare le prestazioni di recupero precoce soprattutto quando le curve si incrociano.
Verificheremo con RandomForest Classifier; tuttavia, non entreremo di nuovo nei dettagli. Un insieme simile di processi come la regressione logistica può essere eseguito per confrontare.
Random Forest Classifier:
Allo stesso modo, addestra un modello di random forest e prevede sul set di convalida.
rf_model = RandomForestClassifier(random_state=101, n_estimators=100).fit(X_train, y_train)
rf_prediction = rf_model.predict_proba(X_test)
rf_model.score(X_test, y_test)

0.7798295454545454

Probabilistic Calibration (PC):
Il PC accompagna ogni previsione con una stima di probabilità. Se prevediamo di essere sicuri al 99%, e se abbiamo ragione solo il 50% delle volte, questo non è calibrato perché la nostra stima era troppo ottimistica. Allo stesso modo, se prevediamo che siamo sicuri solo al 60% e abbiamo ragione l'80% delle volte, questo non è calibrato perché la nostra stima era troppo pessimistica. In entrambi i casi, il valore atteso del numero o della proporzione di ipotesi corrette (in questo caso la probabilità o la valutazione di confidenza) non corrisponde al valore effettivo. La calibrazione è quindi definita come il grado di approssimazione delle probabilità previste rispetto alle probabilità effettive. Precision e calibrazione, sebbene dipendenti, sono cose molto diverse.
Qui abbiamo le probabilità di classe e le etichette per calcolare i bin per il grafico di calibrazione.

lr_y, lr_x = calibration_curve(y_test, lr_prediction[:,1], n_bins=20)
rf_y, rf_x = calibration_curve(y_test, rf_prediction[:,1], n_bins=20)
fig, ax = plt.subplots()
# only these two lines are calibration curves
plt.plot(lr_x,lr_y, marker='o', linewidth=1, label='lr')
plt.plot(rf_x, rf_y, marker='o', linewidth=1, label='rf')
# reference line, legends, and axis labels
line = mlines.Line2D([0, 1], [0, 1], color='black')
transform = ax.transAxes
line.set_transform(transform)
ax.add_line(line)
fig.suptitle('Calibration plot for Telecom data')
ax.set_xlabel('Predicted probability')
ax.set_ylabel('True probability in each bin')
plt.legend(); plt.show()

 

def bin_total(y_true, y_prob, n_bins):
    bins = np.linspace(0., 1. + 1e-8, n_bins + 1)
    # In sklearn.calibration.calibration_curve the last value in the array is always 0.
    binids = np.digitize(y_prob, bins) — 1
    return np.bincount(binids, minlength=len(bins))

bin_total(y_test, lr_prediction[:,1], n_bins=20)


array([191, 88, 47, 58, 46, 32, 30, 32, 24, 24, 25, 22, 22, 19, 24, 17, 2, 1, 0, 0, 0])


bin_total(y_test, rf_prediction[:,1], n_bins=20)


array([213, 70, 59, 47, 39, 42, 27, 27, 22, 18, 26, 21, 22, 18, 7, 12, 10, 6, 7, 11, 0])

I bin mancanti hanno valori di endpoint del 75%, 85% e 95%. Vogliamo che le nostre previsioni evitino quei contenitori vuoti e diventino discriminatori. La discriminazione va di pari passo con la calibrazione nei problemi di classificazione. A volte viene prima della calibrazione se l'obiettivo nella costruzione di un modello è prendere decisioni automatiche piuttosto che fornire stime statistiche. Qui guardando il numero di punti nel cestino, la foresta casuale (linea arancione) sembra migliore della regressione logistica (linea blu).
Un articolo interessante sulla calibrazione del modello può essere trovato qui per ulteriori letture.
Le tecniche di calibrazione si basano solitamente sulla derivazione di una trasformazione che converte i valori o le probabilità in stime migliori. La maggior parte delle tecniche di trasformazione di solito include il binning o l'ordinamento in caso di classificazione. Consiglierò un test di bontà dell'adattamento (Hosmer-Lemeshow) per la valutazione dell'adattamento del modello. Se sei interessato, puoi leggere questo articolo per saperne di più. 







Calibrazione Probabilità Renzo sui prestiti

Renzo nel modello dei prestiti ha fatto questo.

 

Y_true è la probabilità se la plotti ha una forma strana,lui la ha calibrata con isotomoca.

Si è importato le seguenti librerie e funzione

from pyspark.sql import functions as F
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.metrics import confusion_matrix,accuracy_score, roc_curve, auc
import numpy as np
import pandas as pd
import shap as shap
from sklearn.isotonic import    IsotonicRegression as IR
from matplotlib import pyplot
from sklearn.utils.fixes import signature
import matplotlib.lines as mlines
from sklearn.calibration import calibration_curve

def calib(y, x, nb, tit_cal):

     fig, ax = pyplot.subplots()
     # reference line, legends, and axis labels
     line = mlines.Line2D([0, 1], [0, 1], color='black')
     transform = ax.transAxes
     line.set_transform(transform)
     ax.add_line(line)
     fig.suptitle(tit_cal)
     ax.set_xlabel('Predicted probability')
     ax.set_ylabel('True probability in each bin')

     obs, pred=calibration_curve(y,x, normalize=False, n_bins=nb)
     pyplot.plot(pred, obs, linewidth=0, marker='.')
     pyplot.show()
     pyplot.legend()

e poi  si è creato una nuova colonna p_calib e plottato la nuova probabilità calibrata.

def unnamed(modelnoloans):
    df=modelnoloans.dropna()
    x=df.y_true
    y=df.label
    ir = IR( out_of_bounds = 'clip' )
    ir.fit( x, y )
    # ricalibrazione probabilitÃ  modello
    p_calib = ir.transform( x )
    # calib(y, x, 10000, "Plot Unc. Prob.")
    calib(y, p_calib, 1000, "Plot Unc. Prob.")
 
    df["p_calib"]=p_calib
    return df

   

La nuova probabilità tranne 1 caso non va da 0 a 100 

  

Adesso su questa fai i percentili è puoi dire

 

0.33 andrà nel percentile 99 che hai una probabilita del 33% di fare un prestito.
Devi fare cosi fai i percentili e poi fare la media per ogni percentile

 

Il 99 percentile ti dice che mediamente hai 1% ,se chiami 100 persone fai 1 prestito.
Qui hai tutto il codice di Renzo

from sklearn.metrics import confusion_matrix,accuracy_score, roc_curve, auc, precision_recall_curve, f1_score
import matplotlib.pyplot as plt 
import numpy as np 
import pandas as pd
import seaborn as sns
sns.set_style("white")
from sklearn.isotonic import    IsotonicRegression as IR
from matplotlib import pyplot
import matplotlib.lines as mlines
from sklearn.calibration import calibration_curve

def probabilita(TrainModel, Splittraintest):
    models = TrainModel[0].model
    df =Splittraintest.filter(F.col('train') == 0).drop('train')
    LABEL ='label'

    testData = df.toPandas().set_index('customer_key')
    schema = get_schema(testData)
    df_test = testData.astype(schema, copy=False)
    X_test = df_test
    y_test = X_test.pop(LABEL)
    lgbm_prob = models.predict_proba(X_test)[:, 1]
    # Calibrazione
    ir = IR( out_of_bounds = 'clip' )
    ir.fit( lgbm_prob, y_test )
    p_calib = ir.transform( lgbm_prob )
    # plot calibrazione
    calib(y_test, p_calib, 1000, "Plot Unc. Prob.")
    plt.show()
    df_test['y_true'] = lgbm_prob
    df_test['y_true_calibr'] = p_calib
    df_test['label'] = y_test 
    df_test_last = df_test[['y_true','y_true_calibr','label']]

   
    return spark.createDataFrame(df_test_last.reset_index())

def get_schema(df):
    schema = df.dtypes.apply(lambda x: x.name).to_dict()
    dct2 = {}
    for c, t in schema.items():
        if t == 'object':
            dct2[c] = 'category'
        else:
            dct2[c] = t
    return dct2

def calib(y, x, nb, tit_cal):

     fig, ax = pyplot.subplots()
     # reference line, legends, and axis labels
     line = mlines.Line2D([0, 1], [0, 1], color='black')
     transform = ax.transAxes
     line.set_transform(transform)
     ax.add_line(line)
     fig.suptitle(tit_cal)
     ax.set_xlabel('Predicted probability')
     ax.set_ylabel('True probability in each bin')

     obs, pred=calibration_curve(y,x, normalize=False, n_bins=nb)
     pyplot.plot(pred, obs, linewidth=0, marker='.')
     pyplot.show()
     pyplot.legend()


























































