# Calibrazone Probabilità

Questo documento lo devi vedere tutto:

* Calibrazione delle Probabilità di Modelli Boosting
* Calibrazione delle Probabilità se nel training set hai fatto un **undersamplig** o **oversampling**
* Calibrazione della probabilità per classi sbilanciate.
* Calibrazione Probabilità Renzo sui Prestiti
* Calibrazione di Platt
* Calibrate Probabilities for Imbalanced Classification

## Calibrazione delle Probabilità di Modelli Boosting

Un modello Boosting non restituisce delle probabilità vedremo come trasformare l’output delle probabilità restituita in **probabilità vera**.

Mi sono creato il seguente esempio in :

![image](https://user-images.githubusercontent.com/18244055/234573469-d1fc208a-c8a5-488a-9116-db9c14644d62.png)

![image](https://user-images.githubusercontent.com/18244055/234573513-5d4951e8-17dd-4a09-bee4-d5467449586f.png)

Ho l’esempio del modello di **Compact**.

La prima cosa da fare è vedere l’incidenza della variabile Target:

```
df = SplitTrainTest.agg(F.mean('label_2m').alias('snap_ratio'))

```

![image](https://user-images.githubusercontent.com/18244055/234573966-a21eea8a-96eb-4e9a-bee1-e7d9ced6d5c5.png)

Hai un’incidenza dell’ **8%.**

Adesso treno il modello e lo applico e mi plotto la probabilità che mi restituisce il modello:

```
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
```

![image](https://user-images.githubusercontent.com/18244055/234574204-7adfda05-74a0-46ed-8a3e-13f911ca01b9.png)

**Come vedi ha una forma strana**

Adesso mi calcolo la probabilità media data dal modello verso l’incidenza vera:

```
df = unnamed_2.agg(F.mean('label').alias('means_label'), 
                        F.mean('y_true').alias('y_true'))

```

![image](https://user-images.githubusercontent.com/18244055/234574585-64ecad77-dfa8-43b5-a711-a05bacf03af0.png)

Come vedi ho un’incidenza del 44% ,quando effettivamente il fenomeno ha un’incidenza del 8%.

Applico una **calibrazione isotomica(hai diversi tipi di calibrazione)** della probabilità del modello 

```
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
```

![image](https://user-images.githubusercontent.com/18244055/234574884-c706e165-6310-432b-887e-edde54c5d53b.png)

Come vedi la probabilità adesso la probabilità è sulla retta ottimale.

Ecco l’output:

![image](https://user-images.githubusercontent.com/18244055/234578970-d9538871-6f91-4729-b1e8-c29b9804be0e.png)

Se adesso vedo incidenza della probabilità:

```
df = unnamed_2_1.agg(F.mean('label').alias('means_label'), 
                        F.mean('y_true').alias('y_true'), 
                        F.mean('y_true_calibr').alias('y_true_calibr'))
```

![image](https://user-images.githubusercontent.com/18244055/234579175-eadc37e6-c525-4bc0-a330-4e5a7ca51e18.png)

Come vedi adesso l’incidenza della probabilità calibrata è uguale a quella della variabile target.

Adesso devi usare **y_true non la probabilità calibrata** per definire i percentili,mentre la probabilità calibrata per calcolara le probabilità medie dei percentili.

```
df = unnamed_2_1.select('*', (F.percent_rank().over(Window.partitionBy().orderBy(F.col('y_true')))).alias('percent_rank'))\
    .withColumn('percentile', (F.col('percent_rank')*100).cast('integer'))\
    .withColumn('percentile', F.when(F.col('percentile') == 100, F.lit(99)).otherwise(F.col('percentile')))\
    .groupby('percentile').agg(F.mean('y_true').alias('y_true'),F.mean('y_true_calibr').alias('prob_media'),F.mean('label').alias('label'))

```

![image](https://user-images.githubusercontent.com/18244055/234579354-7f34e30b-faee-4c7f-b746-948b887512cf.png)

Come vedi le probabilità calibrate medie e le probabilità vere sono molto simili,mentre quella di output è completamente diversa.

Puoi dire che il 99 percentile ha una probabilità media del 35%,cioè becco 35 clienti su cento che fanno il prestito.Se ti chiedono le probabilità per percentili sono queste.


## Calibrazione delle Probabilità se nel training set hai fatto un undersamplig o oversampling

Mi sono creato il seguente esempio in :

![image](https://user-images.githubusercontent.com/18244055/234584198-2cadd1d0-65c6-4fe1-8c90-51081730c21a.png)

![image](https://user-images.githubusercontent.com/18244055/234584236-a625d865-d48f-4945-a3b5-361fd85ea24b.png)

La prima cosa che faccio è vedere incidenza variabile target:

```

df = rownull.agg(F.count("*").alias('n'),F.mean('label').alias('snap_ratio'))

```

![image](https://user-images.githubusercontent.com/18244055/234584795-66c23536-c5af-4749-a337-2b2de31903bc.png)


Come vedi incidenza è bassa 0,02%. Faccio un **undersampling**, mantengo tutti gli 1 e riduco gli zeri:

```
trainingData = df.sampleBy('label', fractions={0: 0.015, 1: 1}, seed=0) 
```

Ho preso solo 1,5% degli 0 e tutti gli 1.Ecco la nuova incidenza della variabile Target

![image](https://user-images.githubusercontent.com/18244055/235068950-0c96f69b-8389-4b0f-a09e-a99191642949.png)

Quasi lo 0,2%.

Adesso treno il modello sul dataset **undersampling** e lo applico al dataset iniziale con 700K di record e mi plotto la probabilità che mi restituisce il modello:

```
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
```

![image](https://user-images.githubusercontent.com/18244055/235069099-f751ef9a-5a61-4629-b1b7-942ce530e24c.png)

Come vedi ha una forma strana.Adesso mi calcolo la probabilità media data dal modello 

```
df = prob.agg(F.mean('y_true').alias('y_true'))
```

![image](https://user-images.githubusercontent.com/18244055/235069196-28baace7-83f0-4029-abae-1807e8dab092.png)

Il 23%.

La prima cosa che devo fare è ricalibare la probabilità in funzione dell’**undersampling** che ho fatto:

```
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
```

**beta** è il valore iniziale dell’incidenza della variabile target:

![image](https://user-images.githubusercontent.com/18244055/235070056-bc9d09e0-813f-476d-9ed0-7d1ccaa18a55.png)

Come prima mi sono fatto restituire per ogni record la probabilità corretta:

![image](https://user-images.githubusercontent.com/18244055/235070413-bb75322f-09e2-4e17-82b7-e25c99126734.png)

Se faccio la media della **'lgb_proba_cali'**

![image](https://user-images.githubusercontent.com/18244055/235071476-0e092ef4-11c8-45f1-b192-66f0c04158a6.png)

È più bassa della probabilità vera.

Adesso Applico la **calibrazione isotomica**

```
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
```

Se guardi il grafico 

![image](https://user-images.githubusercontent.com/18244055/235071728-4854efb0-2df3-4192-a79d-66c57cc555a8.png)

Non è perfettamente sulla riga ottimale. Ma se cacolo l’incidenza:

```
df = unnamed_2_1_1.agg(F.mean('label').alias('means_label'), 
                        F.mean('y_true').alias('y_true'), 
                        F.mean('y_true_calibr').alias('y_true_calibr'))

```
![image](https://user-images.githubusercontent.com/18244055/235072086-95a79cbd-69ec-4754-b870-f895ba8f836c.png)

Come vedi è uguale.

## Calibrazione della probabilità per classi sbilanciate.

Sfortunatamente, le probabilità simili alle probabilità previsti da molti modelli non sono calibrate. Ciò significa che potrebbero essere troppo sicuri in alcuni casi e poco sicuri in altri casi. **Peggio ancora, la distribuzione di classi fortemente asimmetrica presente nei compiti di classificazione sbilanciati può comportare una distorsione ancora maggiore nelle probabilità previste poiché favoriscono eccessivamente la previsione della classe maggioritaria.**

Ha questo indirizzo ho trovato delle slide molto utili https://amueller.github.io/COMS4995-s20/slides/

![image](https://user-images.githubusercontent.com/18244055/235072646-37244b2e-2362-404d-8520-9a6d59d0644e.png)

Quello che mi interessa e **aml-10-calibration-imbalanced-data**

Applico per prima una Regressione Logistica ad un dataset fortemente sbilanciato

```
from sklearn.linear_model import LogisticRegressionCV
lr = LogisticRegressionCV().fit(X_train, y_train)
```

La **convalida incrociata** viene utilizzata per scalare le probabilità previste dal modello, impostate tramite l'argomento "cv". Ciò significa che il modello è adatto al set di addestramento e calibrato sul set di test, e questo processo viene ripetuto k volte per le k volte in cui le probabilità previste vengono mediate tra i run.

L'impostazione dell'argomento **"cv"** dipende dalla quantità di dati disponibili, sebbene sia possibile utilizzare valori come 3 o 5. È importante sottolineare che la divisione è stratificata, il che è importante quando si utilizza la calibrazione delle probabilità su set di dati sbilanciati che spesso hanno pochissimi esempi di classe positiva. 

I grafici xhe vedi sotto si trovano qui:

https://amueller.github.io/aml/04-model-evaluation/11-calibration.html

```
from sklearn.calibration import calibration_curve
probs = lr.predict_proba(X_test)[:, 1]
prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=5)
print(prob_true)
print(prob_pred)
[ 0.2    0.303  0.458  0.709  0.934]
[ 0.138  0.306  0.498  0.701  0.926]
```

Influenza del **numero di bins n_bins**

```
fig, axes = plt.subplots(1, 3, figsize=(16, 6))
for ax, n_bins in zip(axes, [5, 20, 50]):
    plot_calibration_curve(y_test, probs, n_bins=n_bins, ax=ax)
    ax.set_title("n_bins={}".format(n_bins))
```

![image](https://user-images.githubusercontent.com/18244055/235075646-816a192b-7288-4c83-9a38-920343844c9c.png)


**Calibrazione di una Random Forest**

```
from sklearn.calibration import CalibratedClassifierCV
X_train_sub, X_val, y_train_sub, y_val = train_test_split(X_train, y_train,
                                                          stratify=y_train, random_state=0)
rf = RandomForestClassifier().fit(X_train_sub, y_train_sub)
scores = rf.predict_proba(X_test)[:, 1]
plot_calibration_curve(y_test, scores, n_bins=20)
```

applico le calibrazioni **sigmoide** e **isotomic**

```
cal_rf = CalibratedClassifierCV(rf, cv="prefit", method='sigmoid')
cal_rf.fit(X_val, y_val)
scores_sigm = cal_rf.predict_proba(X_test)[:, 1]
cal_rf_iso = CalibratedClassifierCV(rf, cv="prefit", method='isotonic')
cal_rf_iso.fit(X_val, y_val)
scores_iso = cal_rf_iso.predict_proba(X_test)[:, 1]
```

non so cos’è **cv=’prefit’**

![image](https://user-images.githubusercontent.com/18244055/235078187-1e7f48c4-20a1-4295-9c53-d354ed1ab489.png)

Adesso applico  senza **cv=’prefit’**

```
cal_rf_iso_cv = CalibratedClassifierCV(rf, method='isotonic')
cal_rf_iso_cv.fit(X_train, y_train)
scores_iso_cv = cal_rf_iso_cv.predict_proba(X_test)[:, 1]
```

![image](https://user-images.githubusercontent.com/18244055/235078862-3e0f4374-e48b-403e-8981-9b25fd36ab86.png)


Capisci come si fanno questi grafici

Il modo più comune per controllare la calibrazione del modello è creare un grafico di calibrazione. Tali grafici mostrano qualsiasi potenziale discrepanza tra le probabilità previste dal modello e le probabilità osservate nei dati. Per modelli perfettamente calibrati, dovremmo osservare una retta corrispondente alla funzione identità: le probabilità stimate sono sempre le stesse di quelle reali. Migliore è la calibrazione, più la curva del tracciato è vicina a questa linea retta.
Il grafico viene creato prelevando in primo luogo un set di campioni di dati (idealmente uno separato dai set di addestramento e test) e ottenendo le previsioni del classificatore per esso. Le probabilità risultanti vengono quindi divise in più bin (il numero di bin è spesso 10) che rappresentano gli intervalli di possibili risultati (ad esempio [0-0,1), [0,1-0,2) ecc.). Per ogni contenitore viene calcolata la percentuale di campioni positivi. Con un modello perfettamente calibrato, ci aspettiamo che la percentuale corrisponda al centro del bin, ad esempio, per bin [0,9, 1,0] ci aspettiamo che il 95% dei campioni sia positivo.
Diamo un'occhiata a un grafico di esempio per un modello di foresta casuale:

![image](https://user-images.githubusercontent.com/18244055/235080688-bfe51bca-ac3d-4379-a3f4-a7d271ce7d82.png)

Questa particolare forma a S della curva di calibrazione è piuttosto comune per alcuni modelli: significa che il classificatore sovrastima quando prevede probabilità basse e sottostima quando prevede quelle alte. Ad esempio, dal grafico sopra possiamo vedere che, per i campioni per i quali il modello prevedeva che la possibilità di essere positivi fosse intorno al 30%, solo il 10% di essi era effettivamente positivo. Al contrario, quasi tutti i campioni con previsioni del 90% sono risultati positivi. La linea diagonale tratteggiata rappresenta un modello perfettamente calibrato.

Quando si stima la calibrazione del modello, non è necessario fare affidamento solo sulle informazioni visive. La calibrazione può essere misurata utilizzando il punteggio Brier, di cui puoi leggere qui. In sostanza, ha la stessa formula dell'errore quadratico medio, ma viene utilizzato nel contesto del confronto delle previsioni di probabilità con i risultati effettivi osservati di alcuni eventi. Il punteggio Brier assume valori da 0 a 1 (più basso è, meglio è) con 0 che significa calibrazione perfetta con probabilità previste che corrispondono perfettamente alle osservazioni.

https://wttech.blog/blog/2021/a-guide-to-model-calibration/

Nel trainin set ho il  36,92%, del  test è del 16,5%.

```
def recalibrate_prediction(pred, train_pos_ratio=0.3692, test_pos_ratio=0.165):
    a = test_pos_ratio / train_pos_ratio
    b = (1 - test_pos_ratio) / (1 - train_pos_ratio)
    return a * pred / (a * pred + b * (1 - pred))
df_submission['is_duplicate'] = df_submission['is_duplicate'].map(recalibrate_prediction)
```

Qui hai una libreria per la calibtrazione:
https://pythonrepo.com/repo/uncertainty-toolbox-uncertainty-toolbox-python-deep-learning





