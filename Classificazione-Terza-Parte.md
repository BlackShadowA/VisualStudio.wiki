# Calibrazone Probabilità

Questo documento lo devi vedere tutto:

* Calibrazione delle Probabilità di Modelli Boosting
* Calibrazione delle Probabilità se nel training set hai fatto un **undersamplig** o **oversampling**
* Calibrazione della probabilità per classi sbilanciate.
* Calibrazione Probabilità Renzo sui Prestiti
* Aggiustamento probabilità Oversampling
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

**Prediction & Calibration Techniques to Optimize Performance of Machine Learning Models**
https://towardsdatascience.com/calibration-techniques-of-machine-learning-models-d4f1a9c7a9cf
Calibrazione è una tecnica di post-elaborazione per migliorare la distribuzione degli errori di un modello predittivo.
La valutazione dei modelli di machine learning (ML) è un passaggio cruciale prima della distribuzione. Pertanto, è essenziale passare attraverso un'analisi comportamentale di un modello ML. In molte applicazioni della vita reale, oltre all'errore medio del modello, è anche importante sapere come viene distribuito questo errore e quanto bene vengono effettuate le stime di probabilità. In base alla mia esperienza, molte tecniche ML attuali sono buone nei risultati complessivi ma hanno una cattiva valutazione della distribuzione dell'errore. Discuterò le tecniche di calibrazione comuni e le misure di calibrazione utilizzando la classificazione.
Dal contesto scientifico, l'obiettivo principale dei metodi ML è costruire un'ipotesi (modello) da un dato set di dati. Dopo il processo di apprendimento, la qualità dell'ipotesi deve essere valutata nel modo più preciso possibile.
Le misure comuni sono l'accuratezza (l'inverso dell'errore), la misura f o la media macro per il modello basato sulla classificazione. Nella classificazione probabilistica, oltre alla percentuale di istanze correttamente classificate, vengono utilizzate altre misure come logloss, errore quadratico medio (MSE) (o punteggio di Brier) o area sotto la curva ROC (AUROC). Se le uscite non sono binarie ma sono numeri mobili compresi tra 0 e 1, i punteggi possono essere utilizzati per la classifica. Ma i numeri fluttuanti tra 0 e 1 portano a probabilità, e come facciamo a sapere se possiamo fidarci di loro come probabilità?
Perché abbiamo bisogno del classificatore calibrata:
Vogliamo un buon classificatore per identificare tra veri positivi e veri negativi. Tratteremo qui i dati dei clienti delle telecomunicazioni; quindi nell'analisi "Churn" ci aspetteremmo che il classificatore attivi un flag tra "Churn" e "NoChurn", che ci consente di calibrare la sensibilità di questo modello regolando la soglia. Ciò significa che, se il classificatore è in grado di rilevare il 90% di possibilità di "abbandono", le aziende dovrebbero vederlo come una vera etichetta. Inoltre, la maggior parte dei dati relativi alla classificazione è fortemente sbilanciata laddove il numero di "Churn" è molto inferiore a "NoChurn". Quindi, potremmo voler ricampionare i dati per bilanciarli, e in questo modo potremmo indurre qualche distorsione al nostro modello rendendolo troppo aggressivo.


**Binary Classification**

Quando abbiamo a che fare con due problemi di classificazione delle classi possiamo sempre etichettare una classe come positiva e l'altra come classe negativa. Il test set è composto da P positivi e N esempi negativi. Un classificatore assegna una classe a ciascuno di essi, ma alcuni dei compiti sono sbagliati. Per valutare i risultati della classificazione contiamo il numero di veri positivi (TP), veri negativi (TN), falsi positivi (FP) (in realtà negativi, ma classificati come positivi) e falsi negativi (FN) (in realtà positivi, ma classificati come negativi ) esempi. Tieni conto:

![image](https://user-images.githubusercontent.com/18244055/235122906-3ac3e6fd-4091-4d2a-bd15-8a3e71fb44ba.png)


Il classificatore ha assegnato gli esempi TP + FP alla classe positiva e gli esempi TN + FN alla classe negativa. Definiamo alcune misure ben note e ampiamente utilizzate:

![image](https://user-images.githubusercontent.com/18244055/235122974-7d0b2b71-dcfb-4575-b4c6-afd7536e1bd1.png)

Precision e Accuracy sono spesso utilizzate per misurare la qualità di classificazione dei classificatori binari. Si possono definire anche diverse altre misure utilizzate per scopi speciali. Li descriviamo nelle sezioni seguenti
Probabilistic classifiers:
Un classificatore probabilistico è una funzione f : X → [0, 1] che mappa ogni esempio x su un numero reale f(x). Normalmente si seleziona una soglia t per la quale gli esempi in cui f(x) ≥ t sono considerati positivi e gli altri sono considerati negativi. Ciò implica che ogni coppia di classificatore probabilistico e soglia t definisce un classificatore binario. Le misure definite nel paragrafo precedente possono quindi essere utilizzate anche per i classificatori probabilistici, ma sono sempre una funzione della soglia t. Si noti che TP(t) e FP(t) sono sempre funzioni discendenti monotone. Per un insieme di esempi finito, sono graduali, non continui. Variando t otteniamo una famiglia di classificatori binari.

**Logistic Regression**

L'utilizzo dell'algoritmo ML e della variabile dipendente qui churn 1 o churn 0 è categorico. Il modello addestrato può essere utilizzato per prevedere se un cliente ha abbandonato o meno sul set di dati di test. I risultati vengono salvati in "prediction_test" e successivamente il punteggio di precisione viene misurato e stampato.

```
lr_model = LogisticRegression(solver='lbfgs').fit(X_train, y_train)
lr_prediction = lr_model.predict_proba(X_test)
prediction_test = lr_model.predict(X_test)
lr_pred = lr_model.predict(X_test)
print(classification_report(y_test, prediction_test))
```

![image](https://user-images.githubusercontent.com/18244055/235123171-6d6a05d3-ee09-4e98-9e06-db8c821c8762.png)

* Su 557 punti della prima classe (NoChurn) il modello è riuscito ad identificare correttamente 502
* Su 147 punti nella classe 1, il modello ne prevedeva 77 correttamente
* Su 704 totali, il modello ne prevedeva 579 correttamente.

![image](https://user-images.githubusercontent.com/18244055/235123280-938bdb75-de69-453c-b41a-8b65d08f15ef.png)


L’accuracy è dell'82% (precisamente 82,24%). Tuttavia, potrebbe non essere la misura **giusta considerando che i dati sono distorti e la classe target non è bilanciata.** Quindi, esaminiamo la  **Precision, Recall, F-score.**
La matrice di confusione mostra chiaramente le prestazioni del modello suddivise in veri positivi, veri negativi, falsi positivi e falsi negativi.
* La **precision** è la capacità di un classificatore di non etichettare un'istanza positiva che in realtà è negativa. Per ogni classe, è definito come il rapporto tra i veri positivi e la somma di veri e falsi positivi.
* La **recall** è la capacità di un classificatore di trovare tutte le istanze positive. Per ogni classe, è definito come il rapporto tra i veri positivi e la somma dei veri positivi e dei falsi negativi.
* **F1-score** è una media armonica ponderata di precisione e richiamo tale che il punteggio migliore è 1,0 e il peggiore è 0,0.

```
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
```

![image](https://user-images.githubusercontent.com/18244055/235125972-8e7bdae9-fe20-484d-841a-24707e2f1449.png)

La precision (58%) e il recall (52%) per le previsioni nella classe positiva ("Churn") sono relativamente basse. L'area sopra il punto di intersezione è l'area di buone prestazioni. L'altra area sottostante è l'area di scarso rendimento. In linea di principio, questo tipo di calibrazione potrebbe produrre più errori. Infatti, di solito è il caso in cui si vuole ottenere un modello utile per problemi con distribuzione di classi molto sbilanciata, cioè la classe minoritaria ha pochissimi esempi.


**AUROC curve:**

Un modo più visivo per misurare le prestazioni di un classificatore binario è l'area sotto la curva della caratteristica operativa del ricevitore (AUROC). Racconta quanto il modello è in grado di distinguere tra Churn e NoChurn.

```
lr_prediction = lr_model.predict_proba(X_test)
skplt.metrics.plot_roc(y_test, lr_prediction)
```

![image](https://user-images.githubusercontent.com/18244055/235127064-7d2e325b-1a73-4d99-a796-347fe0ad9f88.png)

La media macro calcola la metrica in modo indipendente per ciascuna classe e quindi prende la media (quindi trattando tutte le classi allo stesso modo), mentre una media micro aggrega i contributi di tutte le classi per calcolare la metrica media. Se vogliamo sapere come si comporta complessivamente il sistema in tutti i set di dati, consideriamo la macro media. Non dovremmo prendere alcuna decisione specifica con questa media. D'altra parte, la micro-media è una misura utile quando il nostro set di dati varia in termini di dimensioni.
Quindi, vediamo qui che le curve ROC non mostrano esplicitamente la differenza tra casi bilanciati e sbilanciati. Inoltre, i punteggi AUROC sono inadeguati per valutare le prestazioni di recupero precoce soprattutto quando le curve si incrociano.
Verificheremo con RandomForest Classifier; tuttavia, non entreremo di nuovo nei dettagli. Un insieme simile di processi come la regressione logistica può essere eseguito per confrontare.

**Random Forest Classifier:**

Allo stesso modo, addestra un modello di random forest e prevede sul set di convalida.

```
rf_model = RandomForestClassifier(random_state=101, n_estimators=100).fit(X_train, y_train)
rf_prediction = rf_model.predict_proba(X_test)
rf_model.score(X_test, y_test)

0.7798295454545454
```

**Probabilistic Calibration (PC):**

Il PC accompagna ogni previsione con una stima di probabilità. Se prevediamo di essere sicuri al 99%, e se abbiamo ragione solo il 50% delle volte, questo non è calibrato perché la nostra stima era troppo ottimistica. Allo stesso modo, se prevediamo che siamo sicuri solo al 60% e abbiamo ragione l'80% delle volte, questo non è calibrato perché la nostra stima era troppo pessimistica. In entrambi i casi, il valore atteso del numero o della proporzione di ipotesi corrette (in questo caso la probabilità o la valutazione di confidenza) non corrisponde al valore effettivo. La calibrazione è quindi definita come il grado di approssimazione delle probabilità previste rispetto alle probabilità effettive. Precision e calibrazione, sebbene dipendenti, sono cose molto diverse.
Qui abbiamo le probabilità di classe e le etichette per calcolare i bin per il grafico di calibrazione.

```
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
```

![image](https://user-images.githubusercontent.com/18244055/235130584-8ad629d6-9899-48a7-989d-7dc5aed682cd.png)


```
def bin_total(y_true, y_prob, n_bins):
    bins = np.linspace(0., 1. + 1e-8, n_bins + 1)
    # In sklearn.calibration.calibration_curve the last value in the array is always 0.
    binids = np.digitize(y_prob, bins) — 1
    return np.bincount(binids, minlength=len(bins))

bin_total(y_test, lr_prediction[:,1], n_bins=20)


array([191, 88, 47, 58, 46, 32, 30, 32, 24, 24, 25, 22, 22, 19, 24, 17, 2, 1, 0, 0, 0])


bin_total(y_test, rf_prediction[:,1], n_bins=20)


array([213, 70, 59, 47, 39, 42, 27, 27, 22, 18, 26, 21, 22, 18, 7, 12, 10, 6, 7, 11, 0])

```

I bin mancanti hanno valori di endpoint del 75%, 85% e 95%. Vogliamo che le nostre previsioni evitino quei contenitori vuoti e diventino discriminatori. La discriminazione va di pari passo con la calibrazione nei problemi di classificazione. A volte viene prima della calibrazione se l'obiettivo nella costruzione di un modello è prendere decisioni automatiche piuttosto che fornire stime statistiche. Qui guardando il numero di punti nel cestino, la foresta casuale (linea arancione) sembra migliore della regressione logistica (linea blu).
Un articolo interessante sulla calibrazione del modello può essere trovato qui per ulteriori letture.
Le tecniche di calibrazione si basano solitamente sulla derivazione di una trasformazione che converte i valori o le probabilità in stime migliori. La maggior parte delle tecniche di trasformazione di solito include il binning o l'ordinamento in caso di classificazione. Consiglierò un test di bontà dell'adattamento (Hosmer-Lemeshow) per la valutazione dell'adattamento del modello. Se sei interessato, puoi leggere questo articolo per saperne di più. 

## Calibrazione Probabilità Renzo sui Prestiti

Renzo nel modello dei prestiti ha fatto questo.

![image](https://user-images.githubusercontent.com/18244055/235131191-29f15117-3c10-44c1-8fb2-9384e4a748c6.png)

**Y_true** è la probabilità se la plotti ha una **forma strana**,lui l’ha calibrata con **isotomoca**.

Si è importato le seguenti librerie e funzione:

```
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
```
e poi  si è creato una nuova colonna p_calib e plottato la nuova probabilità calibrata.

```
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
```

![image](https://user-images.githubusercontent.com/18244055/235131645-ea43fe2d-3e0b-4f38-97db-e8dc62d1e5c0.png) 
![image](https://user-images.githubusercontent.com/18244055/235131680-380f7bdb-718a-4770-95e7-798c142b162e.png)

La nuova probabilità tranne 1 caso non va da 0 a 100 

![image](https://user-images.githubusercontent.com/18244055/235140049-4e7340be-79d3-497d-a462-d63d748baf1a.png)

Adesso su questa fai i percentili è puoi dire

![image](https://user-images.githubusercontent.com/18244055/235140095-f2350383-dcac-41c6-ae23-28767102b65b.png)

0.33 andrà nel percentile 99 che hai una probabilita del 33% di fare un prestito.

**Devi fare cosi fai i percentili e poi fare la media per ogni percentile**

![image](https://user-images.githubusercontent.com/18244055/235140196-82f2160e-3e30-4c6a-ad10-3e9fc8b051ce.png)

Il 99 percentile ti dice che mediamente hai 1% ,se chiami 100 persone fai 1 prestito.

Qui hai tutto il codice di Renzo:

```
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
```

## Aggiustamento probabilità Oversampling

Nell’universo d’analisi il target è un evento abbastanza raro (1.91%). Una tale percentuale di target non è sufficiente perché si possa sviluppare il modello su un campione stratificato rispetto al target che mantenga le proporzioni della popolazione.
Si rende necessaria l’estrazione di un campione sbilanciato, che contenga tutto l’evento da prevedere (target= 1) e una quota di “zeri” (target= 0) estratti casualmente impostando un opportuno coefficiente di riduzione. Tale coefficiente è determinato  in modo da avere nel campione una sufficiente quota di evento.
In basso si riporta la tabella che mostra la percentuale di target che si ottiene estraendo circa l’8% degli “zeri”.
L’evento indagato, nel campione, viene così ad avere una penetrazione del 20% circa.

![image](https://user-images.githubusercontent.com/18244055/235140867-9c33af09-6817-49e1-ab94-afcf891d549b.png)


Una volta sviluppato il modello, le probabilità stimate saranno corrette in funzione della disproporzione introdotta.

Una cosa importante se ho la variabile target esempio 27372 per avere il numero degli zero 80 %

devi risolvere :

2.372: 20=x: 80

quindi 

x= (2.372*80)/20

ottieni=136860

![image](https://user-images.githubusercontent.com/18244055/235140971-c84887f1-57e2-40e4-af31-aa5392553e17.png)

questo si chiama downsampling che tu chiami oversampling

**Correzione probabilità a posteriori.**

Vai a correggere la probabilità sulla popolazione su cui applchi il modello:

```
data ct.score_ct_churn_ur_&am_cut.;
   set score_population_flg_&am_cut.;

   PROB_CH_UR= EXP(XB_PREVISTO)/(1+EXP(XB_PREVISTO));//da log(odds) a probabilità*/
   PROB_CH_UR_CORRETTA=
  (PROB_CH_UR*0.0191305/0.1997799)/
( (PROB_CH_UR*0.0191305/0.1997799) + ((1-PROB_CH_UR)*(1-0.0191305)/(1-0.1997799)) );

   P_PROB_CH_UR_CORRETTA=PROB_CH_UR_CORRETTA;

run;

proc rank data=ct.score_ct_churn_ur_&am_cut. out=ct.score_ct_churn_ur_&am_cut. 
            groups=100 descending;
   var P_PROB_CH_UR_CORRETTA;
run;
```

oppure un modo migliore:

Se prima dell’oversampling ho un incidenza del 2% mi creo la variabile:

```
%let pi1=.02; /* incidenza prima dell'oversampling */
```







































































































































































































































































































































































































































































































































































































































































































































































