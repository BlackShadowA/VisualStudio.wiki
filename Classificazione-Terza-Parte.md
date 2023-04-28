# Calibrazone Probabilità

Questo documento lo devi vedere tutto:

* Calibrazione delle Probabilità di Modelli Boosting
* Calibrazione delle Probabilità se nel training set hai fatto un **undersamplig** o **oversampling**
* Calibrazione della probabilità per classi sbilanciate.
* Calibrazione Probabilità Renzo sui Prestiti
* Aggiustamento probabilità Oversampling
* Calibrazione di Platt
* Calibrate Probabilities for Imbalanced Classification
* Calibrating Probability with Undersampling for Unbalanced Classification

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

ho aumentato la mia incidenza con l’oversamplig del 34%

```
proc means data=sasLogis.develop noprint;
var ins;
output out=sum mean=rho1;
run;


data sum;
   set sum;
   call symput('rho1',rho1);
run;

%put &rho1.;
/*0.3463612695  è l’incidenza*/
```

adesso creo il mio modello:

```
proc logistic data=sasLogis.develop des outest=betas2;output out=out p=pwt;
model ins=dda ddabal dep depamt cashbk checks;
run;
```

e la applico ad una nuova popolazione:

```
proc score data=sasLogis.new out=scorato score=betas2 type=parms;
var dda ddabal dep depamt cashbk checks;
run;

/* INS è IL LOG(ODDS) VOGLIO LA PROBAILITà A POSTERIORI*/

data correct;
  set scorato ;
   off=log(((1-&pi1)*&rho1)/(&pi1*(1-&rho1)));/*devo sistemare l’oversampling*/
   p=1/(1+exp(-(Ins-off)));

run;

proc univariate data=correct;
var p;
run;


                 N                       10000    Sum Weights              10000
                 Mean               0.02482851    Sum Observations    248.285092
                 Std Deviation      0.04782774    Variance            0.00228749
                 Skewness           14.9705529    Kurtosis            260.727531
                 Uncorrected SS     29.0371908    Corrected SS        22.8726421
                 Coeff Variation    192.632358    Std Error Mean      0.00047828
```

come vedi l’incidenza è uguale a prima dell’oversampling ,questa cosa la posso fare anche in Spark ,se faccio l’oversampling della variabile target.

Vediamo tutto sulla Correzione un esempio

```
proc univariate data=sasLogis.develop;
var ins;
run;

                 N                       32264    Sum Weights              32264
                 Mean               0.34636127    Sum Observations         11175
                 Std Deviation      0.47581736    Variance            0.22640216
                 Skewness           0.64582871    Kurtosis            -1.5830034
                 Uncorrected SS          11175    Corrected SS        7304.41281
                 Coeff Variation    137.376029    Std Error Mean        0.002649


```

il tasso di incidenza è del 34%

se adesso mi costruisco il modello:
```

proc logistic data=sasLogis.develop des outest=betas1 ;output out=out p=pwt;
model ins=dda ddabal dep depamt cashbk checks;
run;
```
e la applico ad una nuova popolazione:
```
proc score data=sasLogis.new out=scorato score=betas1 type=parms;
var dda ddabal dep depamt cashbk checks;
run;

/* INS è IL LOG(ODDS) VOGLIO LA PROBAILITà A POSTERIORI*/


data correct;
  set scorato ;
  prop_corretta=1/(1+exp(-INS));/*mi calcolo la probailità da log(odds)*/
run;


proc univariate data=correct;
var prop_corretta;
run;



                 N                       10000    Sum Weights              10000
                 Mean               0.34529672    Sum Observations    3452.96722
                 Std Deviation      0.12083185    Variance            0.01460034
                 Skewness           1.65388248    Kurtosis            3.40904124
                 Uncorrected SS     1338.28703    Corrected SS        145.988768
                 Coeff Variation    34.9936289    Std Error Mean      0.00120832

```

**Fondamentale:**
come vedi l’incidenza è quasi identica a quella della popolazione iniziale

Nel caso di Oversamplig:

Se prima dell’oversampling ho un incidenza del 2% mi creo la variabile:

```
%let pi1=.02; /* incidenza prima dell'oversampling */
```

ho aumentato la mia incidenza con l’oversamplig del 34%

```
proc means data=sasLogis.develop noprint;
var ins;
output out=sum mean=rho1;
run;


data sum;
   set sum;
   call symput('rho1',rho1);
run;

%put &rho1.;
/*0.3463612695  è l’incidenza*/
```

adesso creo il mio modello:

```
proc logistic data=sasLogis.develop des outest=betas2;output out=out p=pwt;
model ins=dda ddabal dep depamt cashbk checks;
run;

```

e la applico ad una nuova popolazione:

```
proc score data=sasLogis.new out=scorato score=betas2 type=parms;
var dda ddabal dep depamt cashbk checks;
run;

/* INS è IL LOG(ODDS) VOGLIO LA PROBAILITà A POSTERIORI*/


data correct;
  set scorato ;
   off=log(((1-&pi1)*&rho1)/(&pi1*(1-&rho1)));/*devo sistemare l’oversampling*/
   p=1/(1+exp(-(Ins-off)));

run;

proc univariate data=correct;
var p;
run;

                 N                       10000    Sum Weights              10000
                 Mean               0.02482851    Sum Observations    248.285092
                 Std Deviation      0.04782774    Variance            0.00228749
                 Skewness           14.9705529    Kurtosis            260.727531
                 Uncorrected SS     29.0371908    Corrected SS        22.8726421
                 Coeff Variation    192.632358    Std Error Mean      0.00047828
```

come vedi l’incidenza è uguale a prima dell’oversampling ,questa cosa la posso fare anche in Spark ,se faccio l’oversampling della variabile target.

## Calibrazione di Platt

https://www.kaggle.com/residentmario/notes-on-classification-probability-calibration

Un ottimo modo per verificare le prestazioni delle previsioni di probabilità di un classificatore sul set di dati di interesse è l'utilizzo di una cosiddetta curva di calibrazione. La ricetta per costruire una curva di calibrazione è la seguente:

```
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.fit(X_train, y_train)

# For binary classification tasks predict_proba returns a matrix containing the first class proba in the first entry,
# and the second class proba in the second entry. Since there are only two classes one is just 1 - n of the other.
# The calibration_curve implementation expects just one of these classes in an array, so we index that.
y_test_predict_proba = clf.predict_proba(X_test)[:, 1]

from sklearn.calibration import calibration_curve
fraction_of_positives, mean_predicted_value = calibration_curve(y_test, y_test_predict_proba, n_bins=10)
```

La curva di calibrazione funziona ordinando le probabilità assegnate ai record previsti dalla probabilità riportata dal classificatore. Quindi raccoglie i valori e calcola due cose.
La **fraction_of_positives** è la percentuale di record nel cestino scelto che appartengono effettivamente alla classe dominante. Ciò è determinato osservando quali valori sono effettivamente assegnati a questi punti in y , ed è la verità empirica.

```
fraction_of_positives

array([0.02904391, 0.12188335, 0.22617379, 0.34575163, 0.46207216,
       0.57830751, 0.68499034, 0.7749168 , 0.88011863, 0.97080859])
```

La seconda cosa restituita, **mean_predicted_value**, è la probabilità media di questi punti appartenenti alla classe dominante riportata dall'algoritmo.

```
mean_predicted_value

array([0.03579298, 0.14541738, 0.24774098, 0.34919057, 0.45025961,
       0.54983974, 0.65120976, 0.75286586, 0.85423091, 0.964884  ])
```

Se il classificatore prevede probabilità (tramite predict_proba, se il classificatore supporta questo metodo; ne parleremo più avanti) che sono accurate, allora ci aspettiamo che la percentuale di classificazioni di classi dominanti e le probabilità medie assegnate alle classi dominanti in ciascun bin siano vicine ad un altro. Se non lo sta facendo in modo accurato, vedremo questi due valori divergere.

Possiamo quindi visualizzare i nostri risultati in un semplice diagramma a linee per ispezionare ciò che abbiamo ottenuto:

```
import seaborn as sns

fig, ax = plt.subplots(1, figsize=(12, 6))
plt.plot(mean_predicted_value, fraction_of_positives, 's-')
plt.plot([0, 1], [0, 1], '--', color='gray')

sns.despine(left=True, bottom=True)
plt.gca().xaxis.set_ticks_position('none')
plt.gca().yaxis.set_ticks_position('none')
plt.title("$LogisticRegression$ Calibration Curve", fontsize=20); pass
```

![image](https://user-images.githubusercontent.com/18244055/235143600-68c0bd74-5b60-44f4-a2a9-799887725584.png)


Vediamo qui che LogisticRegression genera previsioni di probabilità che sono estremamente vicine all'ottimale. Parte di ciò è dovuto alla semplicità del set di dati che stiamo utilizzando, ma la maggior parte di ciò è dovuto alla regressione logistica stessa. La regressione logistica tende ad avere previsioni di probabilità abbastanza accurate perché sta ottimizzando le log-odds, che è solo una comoda riaffermazione della probabilità di classe! In altre parole, la probabilità figura direttamente nella funzione di costo che LogisticRegression risolve e, quindi, non sorprende che l'algoritmo produca stime di probabilità imparziali.

RandomForestClassifier mostra il comportamento opposto: gli istogrammi mostrano picchi a circa 0,2 e 0,9 probabilità, mentre le probabilità vicine a 0 o 1 sono molto rare. Una spiegazione per questo è data da Niculescu-Mizil e Caruana [4]: “Metodi come il bagging e le foreste casuali che le previsioni medie da un set di modelli base possono avere difficoltà a fare previsioni vicino a 0 e 1 perché la varianza nei modelli di base sottostanti sarà previsioni di bias che dovrebbero essere vicine a zero o una distanza da questi valori. Poiché le previsioni sono limitate all'intervallo [0,1], gli errori causati dalla varianza tendono ad essere unilaterali vicino a zero e uno. Ad esempio, se un modello deve prevedere p = 0 per un caso, l'unico modo in cui il bagging può ottenere questo risultato è se tutti gli alberi con bag prevedono zero. Se aggiungiamo rumore agli alberi su cui sta facendo la media il bagging, questo rumore farà sì che alcuni alberi prevedano valori maggiori di 0 per questo caso, spostando così la previsione media dell'ensemble con bag da 0. Osserviamo questo effetto più fortemente con random foreste perché gli alberi di livello base addestrati con foreste casuali hanno una varianza relativamente elevata a causa del sottoinsieme delle caratteristiche. Di conseguenza, la curva di calibrazione denominata anche diagramma di affidabilità (Wilks 1995 [5]) mostra una caratteristica forma sigmoidea, indicando che il classificatore potrebbe fidarsi maggiormente della sua "intuizione" e restituire probabilità più vicine a 0 o 1 in genere.

**Probability calibration**

Sapendo che esistono pregiudizi nelle probabilità restituite dai nostri classificatori, abbiamo un modo per correggerli? Sì! In effetti, questo è un problema ben noto, che è stato risolto in pratica principalmente in due modi.

A proposito, nota che la calibrazione delle probabilità funziona su qualsiasi punteggio classificato, non solo sulle probabilità. Quindi, ad esempio, nel caso del classificatore del vettore di supporto, vedendo quanto sono costose le probabilità da generare, possiamo invece scegliere di utilizzare "distanza dal vettore di supporto più vicino" come punteggio.

L'approccio parametrico classico alla calibrazione delle probabilità è chiamato scaling di Platt. Sia xi un record di interesse e sia f(xi) la probabilità assegnata al record dal classificatore. Etichettiamo arbitrariamente le due classi −1 e +1 , in modo tale che sign(f(xi)) sia la classe assegnata a quel record dal classificatore. Quello che vogliamo è P(y=1|xi) ; la probabilità che, dato che osserviamo xi , apparteniamo alla classe y=1 . Quindi risolvi la seguente equazione:

![image](https://user-images.githubusercontent.com/18244055/235143683-623d0440-28f6-4b64-8dc2-c43df3be65ea.png)

Questa è l'equazione di regressione logistica! A e B sono parametri di ridimensionamento, da determinare al momento dell'adattamento (utilizzando una sorta di algoritmo di stima della massima verosimiglianza), che controllano come viene applicato il ridimensionamento. Sono calcolati applicando un algoritmo di stima della massima verosimiglianza, uno che risolve la più piccola differenza tra la probabilità media e la probabilità vera all'interno di ogni quartiere o bin (la misurazione precisa è un dettaglio di implementazione).

Quindi tutto ciò che il ridimensionamento di Platt fa davvero è applicare una trasformazione logistica agli output di probabilità del classificatore. Osservando le curve di calibrazione per i classificatori di vettori di supporto e le foreste casuali, vediamo che tutti questi algoritmi hanno una forma sigmoide per l'errore nelle loro previsioni di probabilità. La trasformazione logistica è un modo conveniente per, dati gli errori di previsione in questa forma, appianare le probabilità in una distribuzione lineare, risultando in probabilità che sono (si spera) più vicine alla verità.

L'approccio alternativo non parametrico a questo problema è il ridimensionamento isotonico. La regressione isotonica è un algoritmo di regressione che adatta una funzione costante a tratti, non decrescente, a una distribuzione di dati. Ecco un esempio di un risultato di regressione isotonica adattato:


La regressione isotonica è occasionalmente utile da sola, ma trova la sua applicazione principale nella risoluzione di questo problema di ridimensionamento. Mentre il ridimensionamento di Platt applica una trasformata logistica ai punteggi generati dal classificatore sottostante, la regressione isotonica applica loro una regressione isotonica, ma l'obiettivo finale (ridurre al minimo l'errore di probabilità cumulativa del vicinato) è lo stesso.

Entrambe le forme di calibrazione della probabilità del classificatore sono fornite dalla pratica trasformata CalibratedClassifierCV. Poiché in entrambi i casi stiamo essenzialmente eseguendo l'apprendimento automatico in aggiunta all'apprendimento automatico, è importante, per evitare l'overfitting, che i dati utilizzati per la correzione siano disgiunti dai dati utilizzati per l'addestramento dei classificatori. Quale dei due algoritmi utilizzare per eseguire la calibrazione può essere specificato al momento della dichiarazione (sigmoide, ovvero Platt o isotonico). Questa trasformazione viene fornita con la convalida incrociata incorporata; per impostazione predefinita vengono utilizzate tre pieghe e viene calcolata la media, ma puoi specificare il tuo numero, se lo desideri.

I grafici che seguono mostrano le ricette per applicare queste trasformazioni ai dati e il risultato che hanno sulle curve di calibrazione (e quindi la bontà di adattamento delle probabilità).

```
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV

# Create the example dataset and split it.
np.random.seed(42)
X, y = make_classification(n_samples=100000, n_features=20, n_informative=2, n_redundant=2)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.9, random_state=42)

fig, ax = plt.subplots(1, figsize=(12, 6))

# Create an uncorrected classifier.
clf = RandomForestClassifier()
clf.fit(X_train, y_train)
y_test_predict_proba = clf.predict_proba(X_test)[:, 1]
fraction_of_positives, mean_predicted_value = calibration_curve(y_test, y_test_predict_proba, n_bins=10)

plt.plot(mean_predicted_value, fraction_of_positives, 's-', color='red', label='Uncalibrated')

# Create a corrected classifier.
clf_sigmoid = CalibratedClassifierCV(clf, cv=3, method='sigmoid')
clf_sigmoid.fit(X_train, y_train)
y_test_predict_proba = clf_sigmoid.predict_proba(X_test)[:, 1]
fraction_of_positives, mean_predicted_value = calibration_curve(y_test, y_test_predict_proba, n_bins=10)

plt.plot(mean_predicted_value, fraction_of_positives, 's-', label='Calibrated (Platt)')
plt.plot([0, 1], [0, 1], '--', color='gray')

sns.despine(left=True, bottom=True)
plt.gca().xaxis.set_ticks_position('none')
plt.gca().yaxis.set_ticks_position('none')
plt.gca().legend()
plt.title("$RandomForestClassifier$ Sample Calibration Curve", fontsize=20); pass
```
![image](https://user-images.githubusercontent.com/18244055/235143808-9e2bc5a8-3505-485c-bccd-a03fa6d752a4.png)


In questo esempio, RandomForestClassifier stava già restituendo punteggi di probabilità relativamente accurati, quindi una correzione non era strettamente necessaria. Tuttavia, vediamo che l'applicazione della trasformazione di Platt ha forse ulteriormente ridotto la distorsione.


## Calibrate Probabilities for Imbalanced Classification

https://machinelearningmastery.com/probability-calibration-for-imbalanced-classification/

Molti modelli di machine learning sono in grado di prevedere una probabilità o punteggi simili alla probabilità per l'appartenenza a una classe.

Le probabilità forniscono un livello di granularità richiesto per la valutazione e il confronto dei modelli, in particolare su problemi di classificazione sbilanciati in cui strumenti come le curve ROC vengono utilizzati per interpretare le previsioni e la metrica ROC AUC viene utilizzata per confrontare le prestazioni del modello, entrambi i quali utilizzano le probabilità.

Sfortunatamente, le probabilità simili alle probabilità previsti da molti modelli non sono calibrati. Ciò significa che potrebbero essere troppo sicuri in alcuni casi e poco sicuri in altri casi. Peggio ancora, la distribuzione di classi fortemente asimmetrica presente nei compiti di classificazione sbilanciati può comportare una distorsione ancora maggiore nelle probabilità previste poiché favoriscono eccessivamente la previsione della classe maggioritaria.

Pertanto, è spesso una buona idea calibrare le probabilità previste per i modelli di apprendimento automatico non lineari prima di valutarne le prestazioni. Inoltre, è buona norma calibrare le probabilità in generale quando si lavora con set di dati sbilanciati, anche di modelli come la regressione logistica che prevedono probabilità ben calibrate quando le etichette di classe sono bilanciate.

In questo tutorial scoprirai come calibrare le probabilità previste per la classificazione sbilanciata.

Dopo aver completato questo tutorial, saprai:

Le probabilità calibrate sono necessarie per ottenere il massimo dai modelli per problemi di classificazione sbilanciati.
Come calibrare le probabilità previste per modelli non lineari come SVM, alberi decisionali e KNN.
Come eseguire la ricerca in griglia di diversi metodi di calibrazione della probabilità su un set di dati con una distribuzione di classi asimmetrica.

**Tutorial Overview**

This tutorial is divided into five parts; they are:
* Problem of Uncalibrated Probabilities
* How to Calibrate Probabilities
* SVM With Calibrated Probabilities
* Decision Tree With Calibrated Probabilities
* Grid Search Probability Calibration with KNN

Problem of Uncalibrated Probabilities

Molti algoritmi di apprendimento automatico possono prevedere una probabilità o un punteggio simile alla probabilità che indica l'appartenenza a una classe.

**Ad esempio, la regressione logistica può prevedere direttamente la probabilità di appartenenza alla classe e le macchine vettoriali di supporto possono prevedere un punteggio che non è una probabilità ma potrebbe essere interpretato come una probabilità.**

La probabilità può essere utilizzata come misura dell'incertezza su quei problemi in cui è richiesta una previsione probabilistica. Questo è particolarmente vero nella classificazione sbilanciata, dove le etichette di classe nitide sono spesso insufficienti sia in termini di valutazione che di selezione di un modello. La probabilità prevista fornisce la base per una valutazione e una selezione del modello più granulari, ad esempio attraverso l'uso di grafici diagnostici ROC e Precision-Recall, metriche come ROC AUC e tecniche come lo spostamento della soglia.

Pertanto, l'utilizzo di modelli di apprendimento automatico che predicono le probabilità è generalmente preferito quando si lavora su attività di classificazione sbilanciate. Il problema è che pochi modelli di machine learning hanno probabilità calibrate.

… per essere utilmente interpretati come probabilità, i punteggi devono essere calibrati.

— Pagina 57, Imparare da set di dati sbilanciati, 2018.

Probabilità calibrate significa che la probabilità riflette la probabilità di eventi veri.

Questo potrebbe creare confusione se si considera che nella classificazione abbiamo etichette di classe corrette o meno invece delle probabilità. Per chiarire, ricorda che nella classificazione binaria, stiamo prevedendo un caso negativo o positivo come classe 0 o 1. Se vengono previsti 100 esempi con una probabilità di 0,8, l'80% degli esempi avrà classe 1 e il 20% avrà classe 0, se le probabilità sono calibrate. Qui, la calibrazione è la concordanza delle probabilità previste con il verificarsi di casi positivi.

Le probabilità non calibrate suggeriscono che c'è una distorsione nei punteggi di probabilità, il che significa che le probabilità sono troppo o poco sicure in alcuni casi.

Probabilità calibrate. Le probabilità corrispondono alla vera probabilità degli eventi.
Probabilità non calibrate. Le probabilità sono troppo sicure e/o poco sicure.
Questo è comune per i modelli di machine learning che non sono addestrati utilizzando un framework probabilistico e per i dati di training che hanno una distribuzione asimmetrica, come le attività di classificazione sbilanciate.

Ci sono due cause principali per le probabilità non calibrate; sono:

Algoritmi non addestrati utilizzando un framework probabilistico.
Distorsioni nei dati di allenamento.
Pochi algoritmi di apprendimento automatico producono probabilità calibrate. Questo perché affinché un modello possa prevedere probabilità calibrate, deve essere addestrato in modo esplicito in un quadro probabilistico, come la stima di massima verosimiglianza. Alcuni esempi di algoritmi che forniscono probabilità calibrate includono:

* Regressione logistica.
* Analisi discriminante lineare.
* Ingenuo Bayes.
* Reti neurali artificiali.

Molti algoritmi prevedono un punteggio simile alla probabilità o un'etichetta di classe e devono essere forzati per produrre un punteggio simile alla probabilità. In quanto tali, questi algoritmi spesso richiedono che le loro "probabilità" siano calibrate prima dell'uso. Esempi inclusi:

* Supporta le macchine vettoriali.
* Alberi decisionali.
* Ensemble di Decision Trees (insaccamento, foresta casuale, aumento del gradiente).
* k-vicini più vicini.

Una distorsione nel set di dati di addestramento, come un'inclinazione nella distribuzione delle classi, significa che il modello prevede naturalmente una probabilità maggiore per la classe maggioritaria rispetto alla classe minoritaria in media.

Il problema è che i modelli possono sovracompensare e dare troppa attenzione alla classe maggioritaria. Questo vale anche per i modelli che in genere producono probabilità calibrate come la regressione logistica.

… le stime delle probabilità di classe ottenute tramite l'apprendimento supervisionato in scenari squilibrati sottostimano sistematicamente le probabilità per le istanze di classi minoritarie, nonostante una calibrazione complessiva apparentemente buona.

— Le stime di probabilità di classe non sono affidabili per i dati sbilanciati (e come risolverli), 2012.

**How to Calibrate Probabilities**

Le probabilità vengono calibrate ridimensionando i loro valori in modo che corrispondano meglio alla distribuzione osservata nei dati di addestramento.

... desideriamo che le probabilità di classe stimate riflettano la vera probabilità sottostante del campione. Cioè, la probabilità di classe prevista (o valore simile alla probabilità) deve essere ben calibrata. Per essere ben calibrate, le probabilità devono riflettere efficacemente la vera probabilità dell'evento di interesse.

— Pagina 249, Modellazione predittiva applicata, 2013.

Le previsioni di probabilità vengono effettuate sui dati di allenamento e la distribuzione delle probabilità viene confrontata con le probabilità attese e regolata per fornire una migliore corrispondenza. Ciò comporta spesso la suddivisione di un set di dati di addestramento e l'utilizzo di una parte per addestrare il modello e un'altra parte come set di convalida per ridimensionare le probabilità.

Esistono due tecniche principali per ridimensionare le probabilità previste; sono il ridimensionamento di Platt e la regressione isotonica.

* Ridimensionamento Platt. Modello di regressione logistica per trasformare le probabilità.
* Regressione isotonica. Modello di regressione pesato dei minimi quadrati per trasformare le probabilità.

Il ridimensionamento Platt è un metodo più semplice ed è stato sviluppato per ridimensionare l'output da una macchina vettoriale di supporto a valori di probabilità. Implica l'apprendimento di un modello di regressione logistica per eseguire la trasformazione dei punteggi in probabilità calibrate. La regressione isotonica è un modello di regressione dei minimi quadrati ponderato più complesso. Richiede più dati di allenamento, sebbene sia anche più potente e più generale. Qui, isotonico si riferisce semplicemente alla mappatura monotonicamente crescente delle probabilità originali sui valori ridimensionati.

Platt Scaling è più efficace quando la distorsione nelle probabilità previste è a forma di sigmoide. La regressione isotonica è un metodo di calibrazione più potente in grado di correggere qualsiasi distorsione monotona.

— Prevedere le buone probabilità con l'apprendimento supervisionato, 2005.

La libreria scikit-learn fornisce l'accesso ai metodi di ridimensionamento Platt e di regressione isotonica per la calibrazione delle probabilità tramite la classe CalibratedClassifierCV.

Questo è un wrapper per un modello (come un SVM). La tecnica di ridimensionamento preferita è definita tramite l'argomento "metodo", che può essere "sigmoide" (ridimensionamento di Platt) o "isotonico" (regressione isotonica).

La convalida incrociata viene utilizzata per scalare le probabilità previste dal modello, impostate tramite l'argomento "cv". Ciò significa che il modello è adatto al set di addestramento e calibrato sul set di test, e questo processo viene ripetuto k volte per le k volte in cui le probabilità previste vengono mediate tra le corse.

L'impostazione dell'argomento "cv" dipende dalla quantità di dati disponibili, sebbene sia possibile utilizzare valori come 3 o 5. È importante sottolineare che la divisione è stratificata, il che è importante quando si utilizza la calibrazione delle probabilità su set di dati sbilanciati che spesso hanno pochissimi esempi di classe positiva. 

```
# example of wrapping a model with probability calibration
model = ...
calibrated = CalibratedClassifierCV(model, method='sigmoid', cv=3)
```

Ora che sappiamo come calibrare le probabilità, diamo un'occhiata ad alcuni esempi di calibrazione delle probabilità per modelli su un set di dati di classificazione sbilanciato.

**Decision Tree With Calibrated Probabilities**

Gli alberi decisionali sono un altro apprendimento automatico altamente efficace che non produce naturalmente probabilità.

Invece, le etichette delle classi vengono previste direttamente ed è possibile stimare un punteggio simile alla probabilità in base alla distribuzione degli esempi nel set di dati di addestramento che cadono nella foglia dell'albero prevista per il nuovo esempio. Pertanto, i punteggi di probabilità di un albero decisionale dovrebbero essere calibrati prima di essere valutati e utilizzati per selezionare un modello.

Possiamo definire un albero decisionale usando la classe scikit-learn DecisionTreeClassifier.

Il modello può essere valutato con probabilità non calibrate sul nostro set di dati di classificazione sbilanciato sintetico.

L'esempio completo è elencato di seguito.
```
# evaluate decision tree with uncalibrated probabilities for imbalanced classification
from numpy import mean
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.tree import DecisionTreeClassifier
# generate dataset
X, y = make_classification(n_samples=10000, n_features=2, n_redundant=0,
    n_clusters_per_class=1, weights=[0.99], flip_y=0, random_state=4)
# define model
model = DecisionTreeClassifier()
# define evaluation procedure
cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
# evaluate model
scores = cross_val_score(model, X, y, scoring='roc_auc', cv=cv, n_jobs=-1)
# summarize performance
print('Mean ROC AUC: %.3f' % mean(scores))
```

L'esecuzione dell'esempio valuta l'albero decisionale con probabilità non calibrate sul set di dati di classificazione sbilanciato.

Nota: i risultati possono variare a causa della natura stocastica dell'algoritmo o della procedura di valutazione o delle differenze nella precisione numerica. Considera di eseguire l'esempio alcune volte e confrontare il risultato medio.

In questo caso, possiamo vedere che l'albero decisionale ha raggiunto un ROC AUC di circa 0,842.

**Mean ROC AUC: 0.842**

Possiamo quindi valutare lo stesso modello utilizzando il wrapper di calibrazione.

In questo caso utilizzeremo il metodo Platt Scaling configurato impostando l'argomento “metodo” su “sigmoide”.
```
# wrap the model
calibrated = CalibratedClassifierCV(model, method='sigmoid', cv=3)
```

Di seguito è riportato l'esempio completo di valutazione dell'albero decisionale con probabilità calibrate per la classificazione sbilanciata.

```
# decision tree with calibrated probabilities for imbalanced classification
from numpy import mean
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.tree import DecisionTreeClassifier
# generate dataset
X, y = make_classification(n_samples=10000, n_features=2, n_redundant=0,
    n_clusters_per_class=1, weights=[0.99], flip_y=0, random_state=4)
# define model
model = DecisionTreeClassifier()
# wrap the model
calibrated = CalibratedClassifierCV(model, method='sigmoid', cv=3)
# define evaluation procedure
cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
# evaluate model
scores = cross_val_score(calibrated, X, y, scoring='roc_auc', cv=cv, n_jobs=-1)
# summarize performance
print('Mean ROC AUC: %.3f' % mean(scores))
```

L'esecuzione dell'esempio valuta l'albero decisionale con probabilità calibrate sul set di dati di classificazione sbilanciato.

Nota: i risultati possono variare a causa della natura stocastica dell'algoritmo o della procedura di valutazione o delle differenze nella precisione numerica. Considera di eseguire l'esempio alcune volte e confrontare il risultato medio.

In questo caso, possiamo vedere che l'albero decisionale ha ottenuto un aumento della ROC AUC da circa 0,842 a circa 0,859.

**Calibrazione Probabilità.**
http://queirozf.com/entries/introduction-to-auc-and-calibrated-models-with-examples-using-scikit-learn
Lo score ottenuto da un classificatore binario (che emette un numero compreso tra 0 e 1) non è necessariamente una probabilità ben calibrata.
Questo non è sempre un problema, perché generalmente richiede punteggi che ordinano correttamente i campioni, anche se in realtà non corrispondono alle probabilità.
Esempio: un classificatore binario di regressione logistica produce naturalmente punteggi che sono probabilità effettive (cioè se riporta un punteggio di 0.9 per un'istanza, significa che quell'istanza sarebbe True 90% delle volte e False 10% delle volte.)

Calibration vs Discrimination
Calibrazione: quanto bene l'output del modello corrisponde effettivamente alla probabilità dell'evento. Può essere misurato dalla statistica di Hosmer-Lemeshow.
Discriminazione: per ogni due esempi A e B dove A è Vero e B è Falso. Può essere misurato dall'AUC.
Se l'ordine per capire come differiscono, immagina quanto segue:

Hai un modello che fornisce un punteggio AUC di 0,52 a ogni istanza True e 0,51 a ogni False. Avrà una perfetta discriminazione (AUC = 1.0) ma una calibrazione molto scarsa (cioè il punteggio ha una correlazione molto piccola con la probabilità dell'evento reale).

La calibrazione è importante nei problemi in cui è necessario prendere decisioni in base agli output del modello

In molti casi, gli scores  di output di questi modelli sono utilizzati per guidare le azioni e aiutare le persone a prendere decisioni.

Il modo naturale per farlo consiste nell'utilizzare le soglie, ovvero definire un valore limite per gli scores e agire sulle istanze che superano tale soglia.


Esempio:

* Se il modello emette probabilità di insolvenza del credito, è possibile che la politica dell'azienda contatterà tutti i clienti il cui rischio predefinito è superiore a 0.6.
* Se il tuo modello produce rischio di insufficienza cardiaca nei prossimi 3 mesi, i medici (o le linee guida mediche) potrebbero dover agire sulle persone il cui rischio è superiore a 0,5, per evitare che l'evento abbia luogo.

Se la calibrazione del tuo modello non è all'altezza, indurre in errore chiunque agisce in base alle sue uscite.

Types of calibration: Sigmoid and Isotonic
Sigmoid Calibration significa semplicemente montare un classificatore di regressione logistica usando le uscite (0 o 1) del modello originale.
Isotonic Calibration (detta anche regressione isotonica) si adatta invece alle uscite del modello originale:
Scikit-learn example: Calibrate a discrete classifier using CalibratedClassifierCV
Qui, stiamo usando solo CalibratedClassifierCV per trasformare un classificatore binario discreto in uno che emette probabilità continous ben calibrate.

![image](https://user-images.githubusercontent.com/18244055/235144902-b53e0c50-8d78-49b1-9de3-e4b31b5d3d5e.png)

![image](https://user-images.githubusercontent.com/18244055/235144941-ad84bd75-0a3a-4db3-8c69-c01d05cd7726.png)

La calibrazione ha trasformato il classificatore discreto in un classificatore continuo i cui risultati possono essere approssimativamente interpretati come probabilità

**Scikit-learn example: Calibrate a continous classifier**

Anche se un modello emette numeri continui da 0 a 1 (prerogativa di predict_proba), ciò non significa che si possa usare ciecamente questi punteggi come probabilità.

![image](https://user-images.githubusercontent.com/18244055/235146079-11cad9bf-0b81-4ea8-912e-a81d80f61462.png)
![image](https://user-images.githubusercontent.com/18244055/235146095-cf8b74f1-5cc1-45d5-bbfd-87ae96551169.png)
![image](https://user-images.githubusercontent.com/18244055/235146125-8809c3bd-05e5-49cf-b90a-496f28386f88.png)
![image](https://user-images.githubusercontent.com/18244055/235146147-3df39b18-7ebd-41b8-910a-f10c375f2655.png)

**GradientBoostingClassifier** supporta già predict_proba ma quellonon significa che i suoi output sono ben calibrati.Diverse tecniche di calibrazione possono dare risultati diversi.

**L'AUC non è quindi la metrica che si vuole controllare se*

* **Vuoi score che puoi interpretare a probabilità**

L'AUC può essere più alta per i modelli che non emettono probabilità calibrate.
In altre parole, se vuoi misurare il rischio che qualcosa accada (malattie cardiache, credit default, ecc.), L'AUC non è la metrica per te.

* **Feature selection**

Se si desidera selezionare le features osservando l'AUC dei modelli addestrati con loro, si può essere fuorviati dall'AUC.
Ciò è dovuto al fatto che l'importanza di una features non può modificare eccessivamente la discriminazione del modello, anche se può aumentare la precisione dell'output delle probabilità.

**Si desidera creare gruppi stratificati in base ai punteggi di output**

Se il tuo modello emette i punteggi di rischio di credito predefinito, una cosa che ti potrebbe essere chiesto di fare è raggruppare quei clienti in valutazioni. Ad esempio, si desidera assegnare la valutazione del credito "A" ai clienti sul 10% inferiore del rischio predefinito, "B" ai clienti con un rischio del 10% -20% e così via, fino a "H".

In altre parole, se hai bisogno di ottenere l'ordine dei tuoi punteggi, l'AUC non è una buona metrica per aiutarti (perché misura la discriminazione, non la calibrazione).


## Calibrating Probability with Undersampling for Unbalanced Classification

Da tradurre assolutamente hai esempio in Python
https://github.com/JLewiste/credit_card_fraud_detection/blob/master/Notebook/Model%20v1.ipynb

Transazioni di carte di credito anonime etichettate come fraudolente o genuine.

I set di dati contengono transazioni effettuate con carte di credito nel settembre 2013 dai titolari di carte europee. Questo set di dati presenta transazioni avvenute in due giorni, in cui abbiamo 492 frodi su 284.807 transazioni. Il set di dati è altamente sbilanciato, la classe positiva (frodi) rappresenta lo 0,172% di tutte le transazioni.

Contiene solo variabili di input numerici che sono il risultato di una trasformazione PCA. Sfortunatamente, a causa di problemi di riservatezza, non possiamo fornire le funzionalità originali e ulteriori informazioni di base sui dati. Caratteristiche V1, V2, ... V28 sono i componenti principali ottenuti con PCA, le uniche caratteristiche che non sono state trasformate con PCA sono 'Time' e 'Amount'. La funzione "Ora" contiene i secondi trascorsi tra ogni transazione e la prima transazione nel set di dati. La funzione 'Quantità' è l'importo della transazione, questa funzione può essere utilizzata per l'apprendimento sensibile al costo dipendente dall'esempio. La funzione "Classe" è la variabile di risposta e assume il valore 1 in caso di frode e 0 altrimenti.

**Dato il rapporto di squilibrio di classe, si consiglia di misurare la precisione utilizzando Area Under the Precision-Recall Curve (AUPRC). L'accuratezza della matrice di confusione non è significativa per la classificazione sbilanciata.**

Il set di dati è stato raccolto e analizzato nel corso di una collaborazione di ricerca tra Worldline e il Machine Learning Group (http://mlg.ulb.ac.be) di ULB (Université Libre de Bruxelles) sul big data mining e il rilevamento delle frodi. Maggiori dettagli sui progetti attuali e passati su argomenti correlati sono disponibili su http://mlg.ulb.ac.be/BruFence e http://mlg.ulb.ac.be/ARTML

**Calibrazione Probabilità**
Come brevemente menzionato sopra, undersampling causa una distorsione nelle probabilità posteriori. Ciò è dovuto alla caratteristica del undersampling casuale, che ridimensiona la classe di maggioranza rimuovendola casualmente fino a quando entrambe le classi hanno lo stesso numero di osservazioni. Questo rende la distribuzione delle classi del set di allenamento diversa da quella del set di test. Quindi, come funziona esattamente la calibrazione delle probabilità utilizzando la teoria del rischio minimo di Bayes su questo problema? - L'idea di base di questo metodo è cercare di ridurre/rimuovere il bias causato dal undersampling casuale tenendo conto del rapporto di sottocampionamento β. Diamo un'occhiata ad alcune definizioni:
Sia ps la probabilità che la predizione sia una classe positiva dopo un sottocampionamento casuale;

**Example**

In questa sezione, vedremo come la tecnica di calibrazione delle probabilità la performance del modello su un problema di classificazione binaria sul famoso dataset di frodi con carta di credito su Kaggle. Questo dataset consiste di 28 caratteristiche PCA (tutte anonime) più la caratteristica Amount. La caratteristica di destinazione è binaria, frode o non frode. La classe positiva è lo 0,17% dell'intero dataset, che è gravemente squilibrato. Passiamo all'esempio con i codici.

```
## config
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io, os, sys, types, gc, re
from sklearn import preprocessing
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score,
confusion_matrix, precision_score, recall_score, precision_recall_curve, f1_score, log_loss
from sklearn.decomposition import PCA
pca = PCA(n_components=1,random_state=42)
from imblearn.under_sampling import RandomUnderSampler
rus = RandomUnderSampler(random_state=42)
from imblearn.ensemble import BalancedBaggingClassifier
from src.functionalscripts.BMR import *
def make_prediction(model,X,threshold):
    y_pred = model.predict_proba(X)
    y_predicted = np.where(y_pred[:,1]>=threshold,1,0)
    return y_pred, y_predicted
def evaluation(true, pred):    
    print('F1-score: ' + str(round(f1_score(true,pred),4)), '\n'
'Precision: ' + str(round(precision_score(true,pred),4)), '\n'
'Recall: ' + str(round(recall_score(true,pred),4)), '\n'
'Log loss: ' + str(round(log_loss(true,pred),4)), '\n'
'Cohen-Kappa: ' + str(round(cohen_kappa_score(true,pred),4)), '\n'
'Confusion matrix:' + '\n' + str(confusion_matrix(true,pred))
```

Ora leggete il set di dati.

```
# read the data
df = pd.read_csv('src/resources/data/creditcard.csv')
```
![image](https://user-images.githubusercontent.com/18244055/235147545-e913b04c-17b5-4ac6-ae5d-28afd3108fa8.png)

La colonna Class è la nostra variabile target e la colonna Amount è l'importo della transazione. Ora vediamo il rapporto della classe positiva.

```
# The percentage of positive class in this dataset
len(df[df['Class']==1])/len(df)
```

La classe positiva è come ho detto sopra, 0,17%. Ora passiamo alla costruzione del modello. Useremo la regressione logistica solo per vedere. Normalizziamo la colonna Amount e dividiamo il dataset in train e test.

```
# Normalise the Amount feature
df['amt'] = preprocessing.normalize(np.array(df['Amount']).reshape(-1,1),
norm='l2')
```

Ora, i dati sono pronti, dividiamo in train (80% di tutti i dati) e test (20% di tutti i dati) dataset e implementiamo **undersampling casuale**.

```
# Split the dataset into train and test, and drop unnecessary features
tr, te = train_test_split(df.drop(['Amount','Time'],1), test_size=.2,random_state=42)
# Rundom Under Sampling (RUS)
tr_x_rus, tr_y_rus = rus.fit_resample(tr.drop(['Class'],1),tr.Class)
```

Possiamo controllare la distribuzione delle classi in train, test e set di allenamento dopo l'**undersampling casuale.**

```
# See the class distribution with features
feats_distribution_rus = pd.DataFrame(pca.fit_transform(tr_x_rus),columns=['after']).reset_index(drop=True)
feats_distribution_rus['Class'] = tr_y_rus
sns.regplot(x='after',y='Class',data=feats_distribution_rus,logistic=True, n_boot=500, y_jitter=.03)
plt.title('Class distribution of training set after undersampling')
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/235147757-a4706f89-5a6d-4f7e-a79e-6c714188836a.png)

Abbiamo la distribuzione del train set nell'angolo in alto a sinistra, la distribuzione dopo undersampling casuale nell'angolo in basso a sinistra e il lato destro sono entrambi i test set (per il confronto). L'asse y mostra la classe e 1 significa che la transazione era una frode e altrimenti non una frode. Possiamo vedere distribuzioni simili nel treno e nel test set in quanto sono stati creati da un campionamento casuale. D'altra parte, nel train set dopo il sottocampionamento casuale dimostra una distribuzione molto diversa dalle altre. Vediamo come questa differenza influisce sui classificatori.
Ora costruisci i modelli. Per il confronto, vediamo anche le prestazioni di RUS bagging (Random Undersampling + bagging).

```
# Logistic regression
logit = LogisticRegression(random_state=42,solver='lbfgs',
max_iter=1000)
# Rundom Under Sampling (RUS)
tr_x_rus, tr_y_rus = rus.fit_resample(tr.drop(['Class'],1),tr.Class)
logit_rus = logit.fit(tr_x_rus,tr_y_rus)
# RUS bagging
bc = BalancedBaggingClassifier(base_estimator=logit,random_state=42)
logit_bc = bc.fit(tr.drop(['Class'],1),tr.Class)
```

Ora implementiamo il metodo di calibrazione delle probabilità usando Bayes Minimum Risk. Qui creiamo beta (rapporto di selezione delle minoranze), tau (soglia) e funzioni di calibrazione.

```
# BMR (Bayes Minimum Risk) implementation
# Pozzolo et al., 2015, Calibrating Probability with Undersampling
class BMR:
    def beta(binary_target):
        return binary_target.sum()/len(binary_target)
    def tau(binary_target, beta):
        return binary_target.sum()/len(binary_target)
    def calibration(prob, beta):
        return prob/(prob+(1-prob)/beta)
```


Applicare queste tecniche di calibrazione a entrambe le probabilità previste da RUS e RUS Bagging.
```
# Calibration
beta = BMR.beta(tr.Class)
tau = BMR.tau(tr.Class,beta)
# with RUS
y_pred_calib_rus = BMR.calibration(prob=logit_rus.predict_proba(te.drop(['Class'],1))[:,1],beta=beta)
y_predicted_calib_rus = np.where(y_pred_calib_rus>=tau,1,0)
# wtih RUS bagging
y_pred_calib_bc = BMR.calibration(prob=logit_bc.predict_proba(te.drop(['Class'],1))[:,1],beta=beta)
y_predicted_calib_bc = np.where(y_pred_calib_bc>=tau,1,0)
```

Ora abbiamo tutte le previsioni, valutiamole e vediamo come sono le loro prestazioni. Ho impostato le soglie per il modello RUS e RUS bagging a 0,5.
```
# Evaluation
## Random Under Sampling (RUS)
y_pred_rus, y_predicted_rus = make_prediction(model=logit_rus, X=te.drop(['Class'],1), threshold=.5)
evaluation(te.Class, y_predicted_rus)
## RUS + Bagging
y_pred_bc, y_predicted_bc = make_prediction(model=logit_bc, X=te.drop(['Class'],1), threshold=.5)
evaluation(te.Class, y_predicted_bc)
## Calibration with Rundom undersampling
evaluation(te.Class, y_predicted_calib_rus)
## Calibration with RUS bagging
evaluation(te.Class, y_predicted_calib_bc)
```

![image](https://user-images.githubusercontent.com/18244055/235147927-36e77e98-dcd1-4798-86fd-007db322faf6.png)

Ecco i risultati. Come ci aspettavamo, ci sono tanti falsi positivi, che possiamo vedere dai punteggi di precision.
 
**Oh aspetta, la calibrazione delle probabilità non ha cambiato nulla?** Ci deve essere qualcosa di sbagliato. Vediamo le distribuzioni di probabilità previste di RUS Bagging con calibrazione. La linea verticale blu è la media della probabilità prevista da RUS Bagging con calibrazione e la linea verticale rossa è la media della probabilità prevista dal modello RUS Bagging. Ovviamente le loro medie sono abbastanza lontane, per la media di probabilità calibrata è 0,0021 e prima della calibrazione è 0,5. Considerando che la classe positiva esiste per lo 0,17% in tutto il dataset, la probabilità calibrata sembra abbastanza vicina alla distribuzione reale.

![image](https://user-images.githubusercontent.com/18244055/235148027-550fe6f9-1acb-494d-9791-38724afb9b91.png)
 

Quindi se modifichiamo la soglia, dovrebbe funzionare meglio e qui possiamo vedere i risultati con le soglie modificate. Le soglie prima della calibrazione e dopo la calibrazione sul modello RUS sono impostate a 0,99 e la calibrazione con RUS Bagging è impostata a 0,8.
```
# Evaluation
## Random Under Sampling (RUS)
y_pred_rus, y_predicted_rus = make_prediction(model=logit_rus, X=te.drop(['Class'],1), threshold=.99)
evaluation(te.Class, y_predicted_rus)
## RUS + Bagging
y_pred_bc, y_predicted_bc = make_prediction(model=logit_bc, X=te.drop(['Class'],1), threshold=.8)
evaluation(te.Class, y_predicted_bc)
## Calibration with Rundom undersampling
evaluation(te.Class, y_predicted_calib_rus)
## Calibration with RUS bagging
evaluation(te.Class, y_predicted_calib_bc)
```
![image](https://user-images.githubusercontent.com/18244055/235148165-9e272ccd-a97a-4ebc-93c8-37d395abf128.png)
 
Come possiamo vedere, dopo la calibrazione questi punteggi sono migliorati, specialmente la differenza tra prima e dopo la calibrazione sul modello di undersampling casuale è significativa.
Quindi, correggendo la probabilità distorta utilizzando la calibrazione della probabilità, potremmo vedere il miglioramento delle prestazioni.


**Adjusting predicted probabilities for sampling**

Diciamo che state guardando le frodi nelle transazioni bancarie, e avete 500 milioni di transazioni e solo 500.000 casi di frode identificati. Ha assolutamente senso prendere un campione di 500.000 casi di controllo e poi adattare i vostri modelli sui casi contro i controlli usando qualsiasi modello complicato vogliate solo per poter ottenere una risposta in un tempo decente sulla vostra macchina locale.
Le probabilità previste da quel campione adattato saranno comunque sbagliate. Ma fortunatamente è abbastanza facile aggiustarle di nuovo alla scala che volete (e questo funzionerà altrettanto bene anche per l'upsampling SMOTE). Illustro usando un esempio in python e XGBoost. La maggior parte degli esempi online mostrano questo per i GLM, ma funziona allo stesso modo per qualsiasi modello che restituisce una probabilità prevista.
Quindi per prima cosa carichiamo le nostre librerie e creiamo alcuni dati simulati. Qui la classe positiva si verifica solo circa il 5% delle volte.

```
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

#Creating simulated data

np.random.seed(10)
total_cases = 1000000
x1 = np.random.uniform(size=total_cases)
x2 = np.random.binomial(1,0.5,size=total_cases)
x3 = np.random.poisson(5,size=total_cases)
y_logit = -1 + 0.3*x1 + 0.1*x2 + -0.5*x3 + 0.05*x1*x2 + -0.03*x2*x3
y_prob = 1/(1 + np.exp(-y_logit))
y_bin = np.random.binomial(1,y_prob)
my_vars = ['x1','x2','x3','y_prob','y_bin']
sim_data = pd.DataFrame(zip(x1,x2,x3,y_prob,y_bin),
                        columns=my_vars)
x_vars = my_vars[:3]
y_var = my_vars[-1]

#Checking the distribution, make intercept larger if
#Not enough 0's to your liking
print( sim_data[y_var].mean() )
sim_data['y_prob'].hist(bins=100)
```

Il modello non è così complicato (solo alcune interazioni), quindi si spera che XGBoost non abbia problemi ad adattarlo. Ma diciamo che siamo nello "scenario della necessità di ridimensionare il campione perché i miei dati sono troppo grandi". Quindi qui creo un set di dati di allenamento che ha una divisione 50/50 per i casi positivi e negativi, e mantengo i dati di test gli stessi.

```
#Creating test/train samples

sim_data['index'] = range(sim_data.shape[0])
train = sim_data[sim_data['index'] <= 700000]
test = sim_data[sim_data['index'] > 700000]

#downsampling the training dataset
#so classes are equal
down_n = train['y_bin'].sum()
down_prop = train['y_bin'].mean()
down_neg = train[train['y_bin'] == 0].sample(n=down_n)
down_pos = train[train['y_bin'] == 1]
train_down = pd.concat([down_neg,down_pos],axis=0)

wrong_pr =  train_down[y_var].mean()
print( wrong_pr )
```

Quindi, se state seguendo in python, wrong_pr qui è esattamente 0,5 per costruzione. Quindi ora adattiamo il nostro modello XGBoost, generiamo le probabilità predette sul dataset di test, e poi disegniamo un grafico di calibrazione dell'ascensore. (Se non avete dimestichezza con XGBoost, vi suggerisco questa serie di video di Statquest. Potete semplicemente far finta che sia una scatola nera qui, però, per ottenere le probabilità predette).

```
#Upping the number of trees for a higher resolution of 
#predicted probabilities
model = XGBClassifier(n_estimators=1000)
model.fit(train_down[x_vars], train_down[y_var])

#making predictions for the test set
#probabilities
y_pred = model.predict_proba(test[x_vars])
test['y_pred_down'] = y_pred[:,1]

#Now looking at the calibration
def cal_data(prob, true, data, bins, plot=False, figsize=(6,4), save_plot=False):
    cal_dat = data[[prob,true]].copy()
    cal_dat['Count'] = 1
    cal_dat['Bin'] = pd.qcut(cal_dat[prob], bins, range(bins) ).astype(int) + 1
    agg_bins = cal_dat.groupby('Bin', as_index=False)['Count',prob,true].sum()
    agg_bins['Predicted'] = agg_bins[prob]/agg_bins['Count']
    agg_bins['Actual'] = agg_bins[true]/agg_bins['Count']
    if plot:
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(agg_bins['Bin'], agg_bins['Predicted'], marker='+', label='Predicted')
        ax.plot(agg_bins['Bin'], agg_bins['Actual'], marker='o', markeredgecolor='w', label='Actual')
        ax.set_ylabel('Probability')
        ax.legend(loc='upper left')
        if save_plot:
            plt.savefig(save_plot, dpi=500, bbox_inches='tight')
        plt.show()
    return agg_bins

cal_down = cal_data(prob='y_pred_down',true=y_var,data=test,bins=60,
                    plot=True, figsize=(6,6)) 
```
![image](https://user-images.githubusercontent.com/18244055/235148502-b6f38711-21b8-45f5-b4ff-e2898ff88188.png)

Oh, potete vedere che la nostra calibrazione è molto cattiva. Sto prevedendo che qualcosa accada l'80% delle volte nel contenitore superiore, ma in realtà accade solo il 20% delle volte. Ma possiamo correggerlo usando una formula di aggiustamento (originariamente ho visto l'idea da Norm Matloff e ho riscritto una funzione R in python).
```
#Rebalancing function

#rewrite from
#https://github.com/matloff/regtools/blob/master/inst/UnbalancedClasses.md
#and https://www.listendata.com/2015/04/oversampling-for-rare-event.htm
def classadjust(condprobs,wrongprob,trueprob):
    a = condprobs/(wrongprob/trueprob)
    comp_cond = 1 - condprobs
    comp_wrong = 1 - wrongprob
    comp_true = 1 - trueprob
    b = comp_cond/(comp_wrong/comp_true)
    return a/(a+b)

test['y_pred_adj'] = classadjust(test['y_pred_down'], wrong_pr, down_prop)

cal_adj = cal_data(prob='y_pred_adj',true=y_var,data=test,bins=60,
                    plot=True, figsize=(6,6))
                    
```
![image](https://user-images.githubusercontent.com/18244055/235148987-cca078f5-f450-4f70-91e3-a1fe7f03af5e.png)
 

Bene, ora siamo molto più vicini. Sta ancora predicendo troppo nelle classi più alte (predice il 40% delle volte quando dovrebbe predire solo il 20%), ma è ben calibrato per le previsioni basse.
Per curiosità, ho stimato il modello XGBoost usando i dati campione originali che sono sbilanciati e ho calcolato il grafico di calibrazione.
```
#What does it look like if I train with original?

model2 = XGBClassifier(n_estimators=1000) 
model2.fit(train[x_vars], train[y_var]) #takes a minute!

#making predictions for the test set
#probabilities
y_pred = model2.predict_proba(test[x_vars])
test['y_pred_orig'] = y_pred[:,1]

cal_adj = cal_data(prob='y_pred_orig',true=y_var,data=test,bins=60,
                    plot=True, figsize=(6,6))

```
 
![image](https://user-images.githubusercontent.com/18244055/235149054-3f9a7310-0926-4b23-a079-40784b8c3075.png)

Quindi questo è leggermente meglio del downsampled XGBoost aggiustato, ma mostra ancora una sovrapredizione per la coda del dataset. Ma la sovraprevisione qui è del 31% contro il 23%, dove prima parlavamo del 40% contro il 20%.
Il motivo per cui queste metriche di calibrazione sono importanti è che per generare stime di quanti soldi il vostro modello sta facendo in pratica si baserà quasi sempre sulla stima corretta delle probabilità previste, che si traducono in veri positivi e falsi negativi. Se il modello non è ben calibrato, le vostre stime di questi saranno gravemente sbagliate.
Non ha sempre importanza, queste trasformazioni non cambiano l'ordine di rango delle previsioni. Quindi diciamo che state sempre e solo prendendo le prime 100 previsioni, questo aggiustamento non cambia quali previsioni sono tra le prime 100. Cambierà però quanti di quei casi vi aspettate che si traducano in veri positivi.

# Trasformazione Probabilità output di un modello Boosting in probabilità 

## Calibrazione delle Probabilità di Modelli Boosting

Un modello boosting non restituisce delle probabilità vedremo come trasformare l’output delle probabilità restituita in **probabilità vera**.

Mi sono creato il seguente esempio in :

![image](https://user-images.githubusercontent.com/18244055/235153735-d2121237-0918-4f39-a3a8-1414710b2af3.png)
 
![image](https://user-images.githubusercontent.com/18244055/235153932-6f0120bc-7753-427f-9a3c-3060db0a9fd1.png)
 

Ho l’esempio del modello di **Compact**.

La prima cosa da fare è vedere l’incidenza della variabile Target:

```
df = SplitTrainTest.agg(F.mean('label_2m').alias('snap_ratio'))
```

![image](https://user-images.githubusercontent.com/18244055/235154091-c32a6a8a-62cf-442b-adc1-8f74a7008394.png)
 

Hai un’incidenza dell’ **8%**.
Adesso treno il modello e lo applico e mi plotto la probabilità che mi restituisce il modello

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

![image](https://user-images.githubusercontent.com/18244055/235154283-7a5a69ec-1cf0-49f9-95a4-87f656fa22cc.png)
 
Come vedi ha una forma strana

Adesso mi calcolo la probabilità media data dal modello verso l’incidenza vera:

```
df = unnamed_2.agg(F.mean('label').alias('means_label'), 
                        F.mean('y_true').alias('y_true'))

```
![image](https://user-images.githubusercontent.com/18244055/235154377-11abc03d-d782-4f19-9410-1cde6a5b492c.png)
 

Come vedi ho un’incidenza del 44% ,quando effettivamente il fenomeno ha un’incidenza del 8%.

Applico una **calibrazione isotomica(hai diversi tipi di calibrazione) della probabilità del modello **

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
![image](https://user-images.githubusercontent.com/18244055/235154510-af684c84-135f-43d4-adae-e2e09074d3a3.png)
 

Come vedi la probabilità adesso la probabilità è sulla retta ottimale.

Ecco l’output:

![image](https://user-images.githubusercontent.com/18244055/235154824-821f28cc-d3e1-4310-88dd-909f9ff26227.png)
 

Se adesso vedo incidenza della probabilità:

```
df = unnamed_2_1.agg(F.mean('label').alias('means_label'), 
                        F.mean('y_true').alias('y_true'), 
                        F.mean('y_true_calibr').alias('y_true_calibr'))

```

![image](https://user-images.githubusercontent.com/18244055/235155010-5430f62b-b85d-4c04-b7e9-58937b7c6875.png)

Come vedi adesso l’incidenza della probabilità calibrata è uguale a quella della variabile target.

Adesso devi usare **y_true non la probabilità calibrata** per definire i percentili.

```
df = unnamed_2_1.select('*', (F.percent_rank().over(Window.partitionBy().orderBy(F.col('y_true')))).alias('percent_rank'))\
    .withColumn('percentile', (F.col('percent_rank')*100).cast('integer'))\
    .withColumn('percentile', F.when(F.col('percentile') == 100, F.lit(99)).otherwise(F.col('percentile')))\
    .groupby('percentile').agg(F.mean('y_true').alias('y_true'),F.mean('y_true_calibr').alias('prob_media'),F.mean('label').alias('label'))
```
![image](https://user-images.githubusercontent.com/18244055/235155107-95f0255a-0d16-461f-bc13-02285fc0c466.png)


Come vedi le probabilità calibrate medie e le probabilità vere sono molto simili,mentre quella di output è completamente diversa.

Puoi dire che il 99 percentile ha una probabilità media del 35%,cioè becco 35 clienti su cento che fanno il prestito.Se ti chiedono le probabilità per percentili sono queste.

# Valutazione Modello classi sbilanciate

Mi sono creato un workbook nella mia utenza:

![image](https://user-images.githubusercontent.com/18244055/235158198-26469416-714d-44aa-8803-c6ab66c11194.png)
 
Mi sono importato il solito dataframes del modello compact:

![image](https://user-images.githubusercontent.com/18244055/235158233-b1c5234e-5333-4923-bfb0-f55604b046ab.png)
 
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

![image](https://user-images.githubusercontent.com/18244055/235158318-8483b627-462a-44b4-b499-38123be68251.png)

Come vedi l’incidenza della variabile target è solo del **6,8%**. Simao difronte ad una classe sbilanciata.
Che cosa significa "bilanciati" per i dati di classificazione binaria? Significa semplicemente che la proporzione di ciascuna classe è uguale. Nella classificazione binaria, i dati sono costituiti da due classi, positiva e negativa.
Prendiamo ad esempio 1000 campioni, una classe è 500 e l'altra è 500 in dati bilanciati. Il 50% dei dati è di classe positiva e viceversa. Una volta spostata verso una classe, la distribuzione diventa distorta e viene chiamata dati sbilanciati.

I dati **sbilanciati** sono comuni nella vita reale, come nel caso del rilevamento delle frodi, del cancro e della conversione dei clienti. Tuttavia, non viene spesso menzionato nei corsi di teoria dell'apprendimento automatico, in base alle mie esperienze di apprendimento. Ecco alcune note utili riassunte dalle mie esperienze personali sui dati reali, che ritengo valga la pena condividere con tutti.

Fino a che punto una distribuzione spostata è considerata sbilanciata? Non esiste una risposta certa. Fortunatamente esistono alcune regole empiriche da seguire: Nel corso online di Google, si considera il 20-40% di classe minoritaria come leggermente sbilanciata, l'1-20% come moderatamente sbilanciata e <1% come estremamente sbilanciata. (Nel video di h2o sulle 10 principali insidie dell'apprendimento automatico, si suggerisce di prendere in considerazione rimedi per i modelli quando la classe di minoranza rappresenta meno del 10% dei dati.

![image](https://user-images.githubusercontent.com/18244055/235158456-fa10c836-1221-48c5-909c-dd74f6010ea8.png)
 
**Perché questo sarebbe problematico? Con un numero così basso di esempi positivi rispetto a quelli negativi, il modello di addestramento passerà la maggior parte del tempo sugli esempi negativi e non imparerà abbastanza da quelli positivi. Ad esempio, se la dimensione del batch è di 128, molti batch non avranno esempi positivi, quindi i gradienti saranno meno informativi.**
Se si dispone di un set di dati sbilanciato, provare prima ad allenarsi sulla distribuzione reale. Se il modello funziona bene e generalizza, il gioco è fatto! In caso contrario, si può provare la seguente tecnica di downsampling e upweighting.
Inoltre, il corso online di Google suggerisce di addestrare il modello sulla distribuzione reale prima di prendere in considerazione eventuali rimedi. Se il modello funziona e si generalizza, siete pronti a partire! In caso contrario, è necessario prendere in considerazione altre strategie per migliorare il modello. Non potrei essere più d'accordo quando ho letto per la prima volta queste linee guida. In base alla mia esperienza personale, il modello funziona solo a volte quando viene adattato alla distribuzione reale - 20%~40% di classe di minoranza - senza ulteriori trattamenti. Tuttavia, sarebbe bello avere un modello adattato alla distribuzione reale, come benchmark per il futuro.
È importante considerare i rimedi quando non funziona sulla distribuzione reale, poiché la maggior parte degli algoritmi di apprendimento automatico apprende i pesi dai dati. Un volume sbilanciato di dati influenzerebbe il processo di apprendimento dell'algoritmo, che imparerebbe molto di più dalla classe maggioritaria. Ci sono alcuni rimedi per la classificazione sbilanciata, ma non è il nostro obiettivo di oggi. Ne parleremo nei prossimi post.

* Selezionare una metrica alternativa Precision -Recall Courve
* Scegliere il cut-off appropriato
* Cost-sensitive learning
* Downsampling e upsampling

**Precision e Recall courve**

Le curve precision-recall traccia i valori predittivo positivo (PPV, asse y) rispetto al tasso di veri positivi (TPR, asse x). Queste quantità sono definite come segue:
 
![image](https://user-images.githubusercontent.com/18244055/235158660-8f4c73c0-0876-48aa-a330-909a4429342f.png)

Calcola la percentuale dei Positivi previsti corretti sui Positivi previsti corretti e Falsi Positvi.Ti dice la percentuale se lo leggi in percentuale degli 1 corretti su tutti gli 1 previsti.

E’ un valore che varia da 0 a 1 più è alto è meglio è.Vuol dire che ha predetto tutti gli 1

![image](https://user-images.githubusercontent.com/18244055/235158711-a16dfb30-0cfc-4d0b-adf4-3c979f897592.png)

Calcola la percentuale tra Positivi previsti corretti su Positivi previsti corretti e i Positivi non previsti (falsi negativi).

Un **classificatore ideale** non commette errori di previsione. Pertanto, otterrà PR di 1.Questa la Precision-Recall courve.


![image](https://user-images.githubusercontent.com/18244055/235158814-42cbfb07-68ac-45e6-902f-e450f47de177.png)

Un **classificatore che separa bene** ma non perfettamente le due classi avrebbe la seguente curva Precision-Recall:
 
![image](https://user-images.githubusercontent.com/18244055/235158882-7d5e5fd6-06d1-4ada-a616-a9a93b0420c7.png)

Un **cattivo classificatore** produrrà punteggi i cui valori sono solo leggermente associati al risultato. Un classificatore di questo tipo raggiungerà un elevato richiamo solo a fronte di una bassa precisione:

![image](https://user-images.githubusercontent.com/18244055/235158955-658d74c5-540f-4409-b244-e7647c288be4.png)

Ho calcolato la **Precision Recall courve** per il modello del compact

```
import pandas as pd
import seaborn as sns
sns.set()   
sns.set_style('whitegrid')
df = get_schema2(complete_2019_distinct_df).drop('modello_di_riferimento','customer_key','dt_riferimento','privacy_profilazione')

df = df.toPandas()
schema = get_schema(df)
df = df.astype(schema, copy=False)
y = df['label']
df = df.drop('label',axis=1)

models = base_model_1[0].model
testData = df

#lgbm_prob = models.predict(X_test,raw_score=False)
lgbm_prob = models.predict_proba(testData)[:, 1]
false_positive_rate, recall, thresholds = roc_curve(y, lgbm_prob)
print(lgbm_prob)
```

Ho riapplicato il modello a tutto il dataset per fare esempio e mi sono calcolato la probabilita e la recall e altre metriche .

Adesso mi calcolo tre grafici tra cui la Precision e Recall Courve

```
fig, axes = plt.subplots(1, 3, figsize=(14, 7))
# ROC curve
fpr, tpr, thresholds = roc_curve(y, lgbm_prob)
ax = axes[0]
ax.plot(fpr, tpr, label='ROC-AUC = {:.4f}'.format(roc_auc_score(y, lgbm_prob)))
#ax.fill_between(fpr, fpr, color='#539ecd')
ax.plot([0, 1], [0, 1], linestyle='dashed')
ax.set_xlabel('False positive rate')
ax.set_ylabel('True positive rate')
ax.set_title('ROC curve')
ax.legend()
# predision-recall curve
precision, recall, thresholds = precision_recall_curve(y, lgbm_prob)
print(f'thresholds = {thresholds}')
ax = axes[1]
ax.plot(recall,precision, label='AP = {:.4f}'.format(average_precision_score(y, lgbm_prob)))
ax.plot([0, 1], [1, 0], linestyle='dashed')
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('Precision-recall curve')
ax.legend()

ax = axes[2]
d = {'indexedLabel':y,'MODEL_PROBABILITY':lgbm_prob}
ll = pd.DataFrame(d)
#sns.histplot(data=ll, x="MODEL_PROBABILITY", hue="indexedLabel", bins=10, ax=ax)
sns.kdeplot(data=ll, x="MODEL_PROBABILITY", hue="indexedLabel", common_norm=False, bw_method=0.15, ax=ax)
ax.set_title('Distribuzione Per Classe')
ax.set_xlabel('Probability')
plt.show()
```

![image](https://user-images.githubusercontent.com/18244055/235159265-1c7fee87-04b5-4dfa-bba9-76cae3bdac2d.png)

Come vedi non è un ottimo modello anche se discrimina e ordina la Precision-Recall courve e la distibuzione Per classe sono di un cattivo classificatore, perchè discrimina si ma non benissimo.


**Scegliere il cut-off appropriato**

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

![image](https://user-images.githubusercontent.com/18244055/235159599-d761a4e0-686a-49c4-aebf-1765451628e8.png)
 

Adesso nel grafico di Precision and recall vs Threshold ti dice che la soglia ottimale è 0.66 più o meno.

**Funzioni utilizzate nel modello**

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
Quando i dati sono **sbilanciati**, l'AUC potrebbe non riflettere le reali prestazioni del classificatore. La definizione di tasso di falsi positivi (FPR) è il numero di falsi positivi diviso per il numero di campioni negativi. Il FPR è considerato migliore quando è più piccolo, poiché indica un minor numero di falsi positivi. Nei dati sbilanciati, l'FPR tende a rimanere su valori piccoli a causa dell'elevato numero di negativi (che rende il denominatore grande). Pertanto, l'FPR diventa meno informativo per le prestazioni del modello in questa situazione.

Di seguito è riportata la matrice di confusione di un set di dati sbilanciato. Come mostra la figura, FPR mostra un valore basso, indicando buone prestazioni del modello. Tuttavia, la precisione - 0,09 - indica che il modello non è in grado di distinguere bene tra due classi e tende a prevedere più campioni negativi. Pertanto, l'AUC PR fornisce una visione alternativa delle prestazioni del modello passando dall'FPR alla precisione.

![image](https://user-images.githubusercontent.com/18244055/235160023-6f270ad6-7523-4072-88e5-e0b983ff8f01.png)
 

Facciamo un'immersione profonda in altri esempi. Ecco la curva ROC e la curva PR dell'output del classificatore binario a vari livelli di separazione e tassi positivi. Negli esempi che seguono, sono stati scelti 5 diversi livelli di separazione - Perfetto, Eccellente, Ottimo, Buono, Casuale - e 3 diversi tassi di positività - 0,5, 0,1 e 0,01 che vanno dall'equilibrato all'estremamente squilibrato. I dati con lo stesso livello di separazione ma con tassi di positività diversi sono tutti campionati dalla stessa distribuzione ma con una diversa frequenza di campionamento.

Come mostra la figura della curva ROC, le prestazioni del modello per i diversi tassi di positività sono le stesse - la forma della curva ROC è quasi identica. D'altra parte, le curve PR raccontano una storia diversa: le prestazioni del modello diminuiscono quando il tasso di positività diminuisce. Quando ci sono più campioni negativi, è comune prevedere un maggior numero di risultati come campioni negativi, causando una diminuzione della precisione. La linea di base dei diversi tassi di positività è mostrata anche con il livello di separazione - Casuale. In particolare, quando si confrontano le curve ROC e PR a parità di tasso positivo, la relazione complessiva tra i vari livelli di separazione è simile in entrambe le curve ROC e PR. Poiché la linea di base si è spostata in base al tasso di positività, è fondamentale confrontare la PR AUC con la linea di base piuttosto che guardare direttamente al valore assoluto della PR AUC. Ad esempio, la PR AUC dello stato Eccellente con tasso di positività dello 0,01 è pari a 0,2. Il valore assoluto della PR AUC non sembra un buon risultato. Tuttavia, è 20 volte migliore dello 0,01 di base!

![image](https://user-images.githubusercontent.com/18244055/235160166-05dd2132-bc5e-4140-9ef6-d3760304420e.png)

![image](https://user-images.githubusercontent.com/18244055/235160186-e45e8ab4-4034-4509-a098-e8bbce0c5edc.png)


Esaminiamo un altro caso. Ci sono due set di dati di esempio con lo stesso valore di AUC (0,8) ma con tassi di positività diversi. Come mostrato nella curva ROC, le curve e i valori di AUC sono tutti uguali, indipendentemente dal tasso di positività. Pertanto, è difficile stabilire quale modello sia migliore solo in base al valore di AUC. Con l'aiuto di PR AUC, si giunge alla conclusione che le prestazioni dell'esempio A sono migliori di quelle dell'esempio B, che ha un valore PR AUC più alto per tutti i tassi di positività.

Come mostrato nelle curve ROC, le curve dell'esempio A sono diverse da quelle dell'esempio B, soprattutto nell'area più a sinistra. Ciò indica che il modello dell'esempio A si comporta meglio nei campioni di rango più elevato, dove un maggior numero di campioni positivi viene classificato correttamente. Il valore AUC non identifica la differenza. Tuttavia, possiamo vedere chiaramente la differenza nel valore e nella curva dell'AUC del PR tra gli esempi A e B.

 
![image](https://user-images.githubusercontent.com/18244055/235160228-e6efa9ce-aef7-4a07-9de1-faa8ca3f1d30.png)

![image](https://user-images.githubusercontent.com/18244055/235160370-4977bbb5-ab69-445a-8554-719a3711c732.png)

![image](https://user-images.githubusercontent.com/18244055/235160403-c79853b8-c73e-4cf9-887c-cb74485b844e.png)

 

In conclusione, il PR AUC consente di differenziare le prestazioni tra dati bilanciati e sbilanciati. Inoltre, aiuta a identificare le prestazioni nell'area di rango superiore.

Quando utilizzare il PR AUC?
Quando due classi sono ugualmente importanti
L'AUC è la metrica da utilizzare se l'obiettivo del modello è ottenere prestazioni uguali per entrambe le classi. La classificazione delle immagini tra cani e gatti è un buon esempio, perché le prestazioni sui gatti sono ugualmente importanti sui cani.

Quando la classe minoritaria è più importante
La PR AUC è la metrica da utilizzare se l'obiettivo del modello è identificare correttamente il maggior numero possibile di campioni positivi. Prendiamo ad esempio i rilevatori di spam: l'obiettivo è trovare tutti gli spam possibili. Le e-mail regolari non sono di alcun interesse - mettono in ombra il numero di positivi.

Non esistono regole definite per selezionare le metriche adatte. Dipende dai dati e dall'applicazione. È importante riflettere a fondo sullo scopo del modello prima di lanciarsi nel processo di modellazione.

Una cosa da notare è che la PR AUC serve come metrica alternativa. Se il modello non funziona dopo la modifica della metrica, esistono altri rimedi per gestire i dati sbilanciati, come il downsampling/upsampling. Ne parleremo nei prossimi post.

 ``` 
## Migliore threshold 
* Metodi Scelta Migliore Soglia
* [CatBoost precision imbalanced classes](https://stackoverflow.com/questions/54437646/catboost-precision-imbalanced-classes)
 ``` 

Nel caso di classi sbilanciate prima di valutare le performance (Precision,Recall e F1/F-score) devi prima :

 ``` 
* Calibrare la probabilità (Documento 08_Calibrazioni_probabilita
* Scegliere la migliore soglia threshold per dati sbilanciati(che vedrai in questo documento
 ``` 
**La distribuzione di classi fortemente asimmetrica presente nei compiti di classificazione sbilanciati può comportare una distorsione ancora maggiore nelle probabilità previste poiché favoriscono eccessivamente la previsione della classe maggioritaria.**

Nei problemi di classificazione binaria, di solito convertiamo il punteggio fornito da un modello in una classe prevista applicando una soglia. Se il punteggio è maggiore della soglia, prevediamo 1, altrimenti prevediamo 0. Questa soglia è solitamente impostata su 0,5, ma è corretta?
Nella classificazione binaria, quando un modello fornisce un punteggio anziché la previsione stessa, di solito è necessario convertire questo punteggio in una previsione che applica una soglia. Poiché il significato del punteggio è di darci la probabilità percepita di avere 1 secondo il nostro modello, è ovvio utilizzare 0,5 come soglia. Infatti, se la probabilità di avere 1 è maggiore di avere 0, è naturale convertire la previsione in 1. 0,5 è la soglia naturale che assicura che la probabilità data di avere 1 sia maggiore della probabilità di avere 0. Ecco perché è la soglia predefinita utilizzata nella libreria scikit-learn di Python quando chiamiamo il metodo predict di un'istanza di estimator.Quindi, perché 0,5 potrebbe non essere una buona idea? Semplicemente, perché è un presupposto e noi, come data scientist, dobbiamo prendere decisioni guidate dai dati e non dai presupposti. A volte 0,5 non è la soglia adatta per raggiungere i nostri obiettivi. Ad esempio, potrebbe non darci un'elevata precisione o potrebbe portare a un alto valore di falsi nella matrice di confusione. Quindi, l'idea è che dobbiamo regolare la soglia in base a una procedura di ottimizzazione di alcune metriche di prestazione. La scelta di una tale metrica dipende dal nostro problema.
Hai questo grafico nel documento  13_Valutazione Modello classi sbilanciate per la scelta della soglia ottimale

![image](https://user-images.githubusercontent.com/18244055/235167411-20acba28-59fd-4ae3-8b41-ad07810dcc5e.png)

Adesso nel grafico di Precision and recall vs Threshold ti dice che la soglia ottimale è 0.66 più o meno.
Metodi Scelta Migliore soglia 
Come vedi tutte queste metriche si basano su un valore soglia che di solito comunemente si usa essere uguale a 0.5 per definire gli 1 e gli 0 le predizioni.Per i dati sbilanciati questo non va bene,va definita una nuova soglia.
Vedremo diversi metodi:
* **Roc_curve**
* * Base
* * Dati Sbilanciati 
* **Optimal Threshold for Precision-Recall Curve(Ottima per dati sbilanciati)**
* **Selezione della Threshold in base alle richieste del Business**

**Roc_curve_Base**
L'idea di utilizzare la curva ROC per regolare la soglia è identificare quella soglia che ci dà l'angolo in alto a sinistra della curva. 
 
![image](https://user-images.githubusercontent.com/18244055/235167773-4ac90265-7784-4e25-9f9c-f09a0c3d0a02.png)

Matematicamente parlando, la soglia p deve soddisfare l'equazione:
 
![image](https://user-images.githubusercontent.com/18244055/235167916-eb8685d5-710c-46f9-b619-c61a16ecdac1.png)

Più in generale, si vuole trovare la soglia che soddisfi quanto segue:
 
![image](https://user-images.githubusercontent.com/18244055/235167955-7997d8b3-988d-4b84-b461-b074e8b6fa9a.png)

Per avere la migliore thresholds basata sulla roc_curve si ottiene

 ``` 
# Selezione migliore thresholds roc_curve
precision, recall, thresholds = roc_curve(y_test,y_test_prob)
optimal_thresholds = thresholds[np.argmin(np.abs(precision + recall -1))]
 ``` 

Un altro modo per calcolarlo che ho visto più spesso è:
Il valore di thresholds ottimale è il punto in cui c'è un alto tasso di veri positivi e un basso tasso di falsi positivi. Secondo questa logica, puoi utilizzare il codice seguente per ottenere il valore:

``` 
fpr, tpr, thresholds = roc_curve(y_test,y_test_prob)
optimal_idx = np.argmax(tpr - fpr)
optimal_threshold = thresholds[optimal_idx]
``` 

Mi sono creato una funzione che lo calcola:

```
    def threshold_from_optimal_tpr_minus_fpr(y, y_scores):
        fpr, tpr, thresholds = roc_curve(y, y_scores) 
        optimal_idx = np.argmax(tpr - fpr)
        return thresholds[optimal_idx], tpr[optimal_idx] - fpr[optimal_idx]

    thre, tpr_fpr = threshold_from_optimal_tpr_minus_fpr(y_test,y_test_prob)
    print("Threshold ottimale =  {}".format(thre))
    print("Threshold tpr_fpr = {}".format(tpr_fpr))
``` 

![image](https://user-images.githubusercontent.com/18244055/235168905-1458d033-7b7a-42d0-bd09-8b8d14bed8fe.png)

La funzione  ti restituisce anche la differenza tra  , che può essere usata anche come soglia
Mi sono creato una funzione che plotta la Roc Curve e 3 Matrici di Confusione nella prima non faccio nessuna scelta della Threshold, nella seconda uso la Threshold ottimale e la terza Threshold tpr_fpr:
``` 
def plot_metric_roc_curve(y_test, y_test_prob):
    from sklearn.metrics import precision_recall_curve
    import seaborn as sns
    from sklearn.calibration import CalibratedClassifierCV, calibration_curve
    plt.clf()
    plt.cla()
    plt.close()
    fig = plt.figure(constrained_layout=False, figsize=(16, 10))
    gs = gridspec.GridSpec(ncols=2, nrows=2, figure=fig)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    # Selezione migliore thresholds roc_curve
    fpr, tpr, thresholds = roc_curve(y_test,y_test_prob) 
    optimal_idx = np.argmax(tpr - fpr)
    thresholds = thresholds[optimal_idx]
    tpr_fpr = tpr[optimal_idx] - fpr[optimal_idx]

    auc = roc_auc_score(y_test, y_test_prob)

    ax0.plot(fpr, tpr, color = "red")
    ax0.plot([0,1], [0,1] , color = "black", ls = "--")
    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.01])
    ax0.set_xlabel('1 - Specificity' , fontsize=12)
    ax0.set_ylabel('Sensitivity' , fontsize=12)
    plt.tick_params(axis='both', which='major', labelsize=12)
    ax0.plot(fpr[optimal_idx],tpr[optimal_idx] ,'o',markersize=10,label="trheshold")
    ax0.set_title(F"ROC CURVE -- AUC = {auc:.3f} -- Optimal Threshold = {thresholds:.2f} -- Optimal {tpr_fpr}", fontsize = 12)
    plt.legend( prop={'size':12} , loc = 4)
    # Matrice di Confusione
    y_test_pred  = [1 if x >= 0.5 else 0 for x in y_test_prob]
    cf = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cf, annot=True, cmap='Blues', fmt=".1f",ax=ax1)
    ax1.set_title("Matrice di Confusione", fontsize = 12)
    # Matrice di Confusione con thresholds scelta
    y_test_pred = [1 if x >= thresholds else 0 for x in y_test_prob]
    cf2 = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cf2, annot=True, cmap='Blues', fmt=".1f",ax=ax2)
    ax2.set_title("Matrice di Confusione con Optimal Threshold", fontsize = 12)
    # Matrice di Confusione con thresholds tpr_fpr
    y_test_pred = [1 if x >= tpr_fpr else 0 for x in y_test_prob]
    cf2 = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cf2, annot=True, cmap='Blues', fmt=".1f",ax=ax3)
    ax3.set_title("Matrice di Confusione con Optimal Threshold tpr_fpr", fontsize = 12)
    plt.show()
    return
``` 
![image](https://user-images.githubusercontent.com/18244055/235168982-85da05e7-1d4d-4f60-8597-656973691b3d.png)
 
Come vedi nella matrice di confusione con soglia definita da Threshold ho molti Veri positivi ma anche molti Falsi Positivi.

**Roc Curve Dati Sbilanciati**
Per i dati sbilanciati cosi come è meglio usare F-score anche per la scelta della soglia è meglio usare F-score.Si calcola la G-means o la media geometrica che è la metrica per la classificazione sbilanciata che, se ottimizzata, cercherà un equilibrio tra sensibilità e specificità che è data da:

``` 
gmeans = tpr * (1-fpr)
ix = np.argmax(gmeans)
print('Best Threshold=%f, G-Mean=%.3f' % (thresholds[ix], gmeans[ix]))
``` 

la Threshold è thresholds[ix]

![image](https://user-images.githubusercontent.com/18244055/235169331-5bb5db25-cf85-4562-948b-3937598be7ba.png)


**Si sceglie la soglia di G-Mean**

Mi sono creato anche in questo caso una funzione:
``` 
def plot_metric_roc_curve(y_test, y_test_prob):
    from sklearn.metrics import precision_recall_curve
    from sklearn.calibration import CalibratedClassifierCV, calibration_curve
    plt.clf()
    plt.cla()
    plt.close()
    fig = plt.figure(constrained_layout=False, figsize=(16, 10))
    gs = gridspec.GridSpec(ncols=2, nrows=2, figure=fig)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    # Selezione migliore thresholds roc_curve
    fpr, tpr, thresholds = roc_curve(y_test, y_test_prob) 
    gmeans = tpr * (1-fpr)
    ix = np.argmax(gmeans)
    thresholds = thresholds[ix]
    gmeans = gmeans[ix]
    auc = roc_auc_score(y_test, y_test_prob)
    ax0.plot(fpr, tpr, color = "red")
    ax0.plot([0,1], [0,1] , color = "black", ls = "--")
    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.01])
    ax0.set_xlabel('1 - Specificity' , fontsize=12)
    ax0.set_ylabel('Sensitivity' , fontsize=12)
    plt.tick_params(axis='both', which='major', labelsize=12)
    ax0.set_title(F"ROC CURVE -- AUC = {auc:.3f} -- Optimal Threshold = {thresholds:.2f}", fontsize = 12)
    plt.legend( prop={'size':12} , loc = 4)
    # Matrice di Confusione
    y_test_pred  = [1 if x >= 0.5 else 0 for x in y_test_prob]
    cf = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cf, annot=True, cmap='Blues', fmt=".1f",ax=ax1)
    ax1.set_title("Matrice di Confusione", fontsize = 12)
    # Matrice di Confusione con thresholds scelta
    y_test_pred = [1 if x >= thresholds else 0 for x in y_test_prob]
    cf2 = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cf2, annot=True, cmap='Blues', fmt=".1f",ax=ax2)
    ax2.set_title("Matrice di Confusione con Optimal Threshold", fontsize = 12)
    # Matrice di Confusione con thresholds scelta
    y_test_pred = [1 if x >= gmeans else 0 for x in y_test_prob]
    cf2 = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cf2, annot=True, cmap='Blues', fmt=".1f",ax=ax3)
    ax3.set_title("Matrice di Confusione con Optimal gmeans Threshold", fontsize = 12)

    plt.show()
    return
``` 

Ho all’interno le tre matrici di confusione.La prima con soglia base 0.5 ,la seconda con soglia la migliore **thresholds** la terza con soglia **G-Mean,che poi per casi sbilanciati è quela da usare.**

![image](https://user-images.githubusercontent.com/18244055/235169591-4387462f-71bc-450e-a83f-b6b4fb372c3c.png)

Per la matrice di confusione basata su gmeans che è quella che dovresti usare prende pochi 1 e pochi falsi positivi.


**Optimal Threshold for Precision-Recall Curve**
Articolohttps://github.com/grahamharrison68/Public-Github/blob/master/Logistic%20Regression%20Thresholds/Logistic%20Regression%20Thresholds.ipynb
A differenza della curva ROC, una curva di **recall** e di **precision** si concentra sulle prestazioni di un classificatore solo sul positivo (classe di minoranza).

La precision è il rapporto tra il numero dei veri positivi diviso per la somma dei veri positivi e dei falsi positivi. **Descrive quanto è bravo un modello a prevedere la classe positiva.** Il recall è calcolato come il rapporto tra il numero di veri positivi diviso per la somma dei veri positivi e dei falsi negativi. Il recall è uguale alla sensibilità.

Una curva di recall e di precision viene calcolata creando etichette di classe nitide per le previsioni di probabilità su una serie di soglie e calcolando la precisione e il richiamo per ciascuna soglia. Viene creato un grafico a linee per le soglie in ordine crescente con recall sull'asse x e precisione sull'asse y.

Un modello no-skill è rappresentato da una linea orizzontale con una precisione che è il rapporto di esempi positivi nel set di dati (ad es. TP / (TP + TN)) o 0,01 nel nostro set di dati sintetico. il classificatore di abilità perfetto ha piena precisione e richiamo con un punto nell'angolo in alto a destra.

Possiamo utilizzare lo stesso modello e set di dati della sezione precedente e valutare le previsioni di probabilità per un modello di regressione logistica utilizzando una curva di richiamo di precisione. La funzione **precision_recall_curve()** può essere utilizzata per calcolare la curva, restituendo i punteggi di precisione e recall  per ciascuna soglia, nonché le soglie utilizzate.

Come fatto prima, l'approccio ingenuo per trovare la soglia ottimale sarebbe calcolare la F-score per ciascuna soglia. Possiamo ottenere lo stesso effetto convertendo direttamente le misure di precision e di recall in F-score; per esempio:

``` 
    def threshold_from_optimal_f_score(y, y_pred):
        precisions, recalls, thresholds = precision_recall_curve(y, y_pred)
        fscores = (2 * precisions * recalls) / (precisions + recalls)
        optimal_idx = np.argmax(fscores)
        return thresholds[optimal_idx], fscores[optimal_idx]


    thresholds, fscores = threshold_from_optimal_f_score(y_test, y_test_prob)
    print(f"Best thresholds = {thresholds}")
    print(f"Best F-score = {fscores}")
``` 
![image](https://user-images.githubusercontent.com/18244055/235170275-1ff54e92-5532-4170-baba-12642334f40f.png)
 

L'esecuzione dell'esempio calcola prima la F-score per ciascuna soglia, quindi individua la thresholds e F.-score con il valore più grande.

In questo caso, possiamo vedere che la migliore F-score è stata 0,24 raggiunta con una thresholds  di circa 0,12.

Viene tracciata la curva di **recall e di precision** e questa volta la soglia con la F-score ottimale viene tracciata con un punto nero più grande.

Questa soglia potrebbe quindi essere utilizzata quando si effettuano previsioni di probabilità in futuro che devono essere convertite da probabilità in etichette di classe nitide.

``` 
def plot_metric_precision_recall_curve(y_test, y_test_prob):
    from sklearn.metrics import precision_recall_curve
    import seaborn as sns
    from sklearn.calibration import CalibratedClassifierCV, calibration_curve
    plt.clf(), plt.cla(), plt.close()
    fig = plt.figure(constrained_layout=False, figsize=(16, 10))
    gs = gridspec.GridSpec(ncols=2, nrows=2, figure=fig)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    # Selezione migliore thresholds precision_recall_curve
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_test_prob)
    fscores = (2 * precisions * recalls) / (precisions + recalls)
    idx = np.argmax(fscores)
    thresholds = thresholds[idx]
    fscores =  fscores[idx]
    auc = roc_auc_score(y_test, y_test_prob)

    # plot the roc curve for the model
    no_skill = len(y_test[y_test==1]) / len(y_test)
    ax0.plot([0,1], [no_skill,no_skill], linestyle='--', label='No Skill')
    ax0.plot(recalls, precisions, marker='.', label='Precision Recall')
    ax0.scatter(recalls[idx], precisions[idx], marker='o', color='black', label='Best')
    ax0.set_title(F"Precision Recall Curve -- AUC = {auc:.3f} -- Optimal Threshold fscores = {fscores:.2f}", fontsize = 12)
    # axis labels
    ax0.set_xlabel('Recall')
    ax0.set_ylabel('Precision')
    plt.legend()

    # Matrice di Confusione
    y_test_pred  = [1 if x >= 0.5 else 0 for x in y_test_prob]
    cf = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cf, annot=True, cmap='Blues', fmt=".1f",ax=ax1)
    ax1.set_title("Matrice di Confusione", fontsize = 12)
    # Matrice di Confusione con thresholds scelta
    y_test_pred = [1 if x >= thresholds else 0 for x in y_test_prob]
    cf2 = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cf2, annot=True, cmap='Blues', fmt=".1f",ax=ax2)
    ax2.set_title("Matrice di Confusione con Optimal Threshold", fontsize = 12)
    # Matrice di Confusione con thresholds fscores
    y_test_pred = [1 if x >= fscores else 0 for x in y_test_prob]
    cf2 = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cf2, annot=True, cmap='Blues', fmt=".1f",ax=ax3)
    ax3.set_title("Matrice di Confusione con Optimal Threshold fscores", fontsize = 12)
    plt.show()
    return
``` 

Ho all’interno le tre matrici di confusione.La prima con soglia base 0.5 ,la seconda con soglia la migliore **thresholds** la terza con soglia **F-score,che poi per casi sbilanciati è quela da usare.**

![image](https://user-images.githubusercontent.com/18244055/235170515-5a6b9cd2-bb26-4b86-937f-53bd57556d15.png)
 
Come vedi la matrice di confusione fscore hai più 1 e meno falsi positivi rispetto alla matrice di confusione fatta prima della RcoCurve sbilanciata.

**Selezione della Threshold in base alle richieste del Business**

Vedremo tre esempi

Esempio 1
Questo terzo tentativo aggiunge due nuovi metodi per calcolare la Threshold  richiesta per un determinato recall (e precision) che possono essere utilizzati per raggiungere le prestazioni richieste dal Business.
```
def threshold_from_desired_recall(y_test, y_test_prob, desired_recall):
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_test_prob)
    desired_recall_idx = np.argmin(recalls >= desired_recall)
    return thresholds[desired_recall_idx], precisions[desired_recall_idx]
```

Il busines richiede di avere una recall pari al 90%
```
desired_recall = 0.9
desired_recall_idx, precisions = threshold_from_desired_recall(y_test, y_test_prob, desired_recall)

print(f"Best thresholds = {desired_recall_idx}")
print(f"Best Precision = {precisions}")
```
![image](https://user-images.githubusercontent.com/18244055/235170699-0ba345b7-e47a-4a00-bfe2-39b99c8037df.png)

```
La threshold è 0.034 .
```

Adesso plotto la matrice di confusione con la soglia indicata

```
y_test_pred  = [1 if x >= desired_recall_idx else 0 for x in y_test_prob]
cf = confusion_matrix(y_test, y_test_pred)
import seaborn as sns
sns.heatmap(cf, annot=True, cmap='Blues', fmt=".1f")
plt.title("Matrice di Confusione per Recall 90%}", fontsize = 12)
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/235170791-f9c2e949-0c22-452f-bc5a-3220a0e83cb9.png)

**La Recall** si calcola 7167/(7167 + 797)=0.89999 che è appunto il 90%
Cioè se mi dicono vogliamo fare un target che becca  il 90% di chi fara un prestito e mandarlo in campagna,basta selezionare gli ndg con probabilità maggiore alla soglia desired_recall_idx.

In questo caso manderei  i veri positivi ed i falsi positivi

![image](https://user-images.githubusercontent.com/18244055/235170853-18764f15-56cd-47bc-9fab-001cf199be65.png)

Sono 78.024 , eposso dire 7167/78024 = 0.09 ,posso dire che su 100 chiamate becco 10 prestiti.

**Esempio 2**
Questo terzo tentativo aggiunge due nuovi metodi per calcolare la soglia richiesta per un determinato recall (e precision) che ora possono essere utilizzati per ottenere le prestazioni richieste dal team di gestione. A questo punto mi stavo lasciando piuttosto trasportare e volevo una versione del ottimizzazione che implementerebbe una funzione di costo personalizzata.
Supponiamo che Business  ci fornisca le seguenti nuove informazioni:
* Ogni vero negativo ci costa £ 10.000.
* Ogni falso positivo ci costa £ 1.000 perché avremmo potuto coinvolgere quei clienti e invece li abbiamo evitati.
* Ogni falso negativo ci costa £ 1.500 perché non siamo riusciti a intervenire e fermare quei clienti inadempienti.
* Ogni vero positivo ci aiuta a prevenire il default del credito e ognuno genera £ 20.000 di nuovo reddito.
Una "funzione di costo" per implementare questo può essere facilmente costruita 

```
def default_cost_function(tn, fp, fn, tp):
    cost = 0
    cost += (tn * -10000) 
    cost += (fp * 1000) 
    cost += (fn * 1500) 
    cost += (tp * -20000) 
    return cost
```

ed ecco la scelta della soglia che minimizza i costi

```
def threshold_from_cost_function(y_test,y_test_prob):
    import numpy as np
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_test_prob)

    def cost_function(tn, fp, fn, tp):
        cost = 0  
        cost += (tn * -10000) 
        cost += (fp * 1000) 
        cost += (fn * 1500) 
        cost += (tp * -20000) 
        return cost

    costs = []
    tns = []
    fps = []
    fns = []
    tps = []
    
    for threshold in thresholds:
        print(threshold)
        y_pred_with_threshold = (y_test_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_with_threshold).ravel()
        costs.append(cost_function(tn, fp, fn, tp))
        tns.append(tn), fps.append(fp), fns.append(fn), tps.append(tp)
    df_cost = pd.DataFrame({'precision':precisions[:-1], 'recall':recalls[:-1], 'threshold':thresholds, 'cost':costs, 'tn':tns, 'fp':fps, 'fn':fns, 'tp':tps})
    
    min_cost = df_cost['cost'].min()
    threshold = df_cost[df_cost['cost']==min_cost].iloc[0]['threshold']

    return threshold, min_cost, df_cost
```

Adesso richiamo la funzione

```
threshold, min_cost, df_cost = threshold_from_cost_function(y_test,y_test_prob,default_cost_function)
print("Threshold = {}".format(threshold))
print(f"Min cost = {min_cost}")
return spark.createDataFrame(df_cost)
```

Mi faccio restituire il dataframes con i costi e le thresholds.
**Importante** ci mette un po’ a girare perché cicla su ogni record ho ridotto il dataframe di test è l’ho portato al 10%

```
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.10, random_state=42, stratify = y)
```

In questo modo gira.
Adesso richiamo la funzione

```
threshold, min_cost, df_cost = threshold_from_cost_function(y_test,y_test_prob)
```

Ecco l’output
 
![image](https://user-images.githubusercontent.com/18244055/235171231-654d54f5-b522-4c4f-a129-637922716a18.png)


Mi sono creato una funzione che mi crea tre plot uno dove hai la thresholds e i costi ed la thresold che minimizza i costi e poi una matrice di confusione normale e la matrice di confusione con la thresolds che minimizza i costi:

```
def plot_metric_precision_decision_curve(df,threshold,y_test, y_test_prob):
    from sklearn.metrics import precision_recall_curve
    import seaborn as sns
    plt.clf(), plt.cla(), plt.close()
    fig = plt.figure(constrained_layout=False, figsize=(16, 10))
    gs = gridspec.GridSpec(ncols=2, nrows=2, figure=fig)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    # plot curve cost
    df = df.sort_values(by=['threshold'])
    ax0.plot(df['threshold'], df['cost'],  marker='.')
    ax0.axvline(threshold, color='red', linestyle='--', label='Boundary')
    ax0.set_xlabel('threshold')
    ax0.set_ylabel('cost')
    ax0.set_title("threshold cost")
    # Matrice di Confusione
    y_test_pred  = [1 if x >= 0.5 else 0 for x in y_test_prob]
    cf = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cf, annot=True, cmap='Blues', fmt=".1f",ax=ax1)
    ax1.set_title("Matrice di Confusione", fontsize = 12)
    # Matrice di Confusione con thresholds Min
    y_test_pred = [1 if x >= threshold else 0 for x in y_test_prob]
    cf2 = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cf2, annot=True, cmap='Blues', fmt=".1f",ax=ax2)
    ax2.set_title("Matrice di Confusione con Optimal Threshold", fontsize = 12)

    plt.show()
    return
```

```
plot_metric_precision_decision_curve(df_cost,threshold,y_test, y_test_prob)
```
![image](https://user-images.githubusercontent.com/18244055/235171345-b01fa159-bd2e-417f-aad6-69ee972e3658.png)
![image](https://user-images.githubusercontent.com/18244055/235171363-f92f6823-e4ac-49a1-812d-484b1dbda08a.png)

 
Il grafico ,questo modello non funziona molto dovrebbe essere cosi :
 
![image](https://user-images.githubusercontent.com/18244055/235171417-cdf814ac-ad65-4375-8ea0-93daf7ce13a2.png)


Ho fatto una prova mettendo nel modello:
**'class_weight' :'balanced',**

Ecco il grafico che ho ottenuto
 
![image](https://user-images.githubusercontent.com/18244055/235171462-2af3dea8-257b-4cb0-b90f-a37f729ee9d0.png)


**Ottimizzazione accurancy**

Posso anche pensare di ottimizzare la soglia anche per altre metriche che si creano dalla matrice di confusione esempio auc,f1 ecc.
Dopotutto, molti dei concorsi di scienza dei dati valutano in base all'accuratezza anche se ero arrivato a considerare che non è sempre, e in effetti non spesso, la migliore misura dell'efficacia di un algoritmo di classificazione.
Detto questo, quando ho inserito la soglia per l'accuratezza ottimale calcolata utilizzando i dati di allenamento nei dati del test, ho aumentato la misura dell'accuratezza delle previsioni di un intero 1% e in una competizione di scienza dei dati che potrebbe fare la differenza!
La versione finale aggiunge un nuovo metodo per calcolare la soglia necessaria per ottimizzare l’accuracy-

```
    def threshold_from_optimal_accuracy(y_test,y_test_prob):
        import numpy as np
        precisions, recalls, thresholds = precision_recall_curve(y_test, y_test_prob)
    
           
        accuracies = []
        tns = []
        fps = []
        fns = []
        tps = []

        for threshold in thresholds:
            y_pred_with_threshold = (y_test >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred_with_threshold).ravel()

            accuracies.append((tp+tn)/(tn+fp+fn+tp))
            tns.append(tn), fps.append(fp), fns.append(fn), tps.append(tp)
        
        df_accuracy = pd.DataFrame({'threshold':thresholds, 'accuracy':accuracies, 'tn':tns, 'fp':fps, 'fn':fns, 'tp':tps})

        max_accuracy = df_accuracy['accuracy'].max()
        threshold = df_accuracy[df_accuracy['accuracy']==max_accuracy].iloc[0]['threshold']

        return threshold, max_accuracy, df_accuracy
```

Adesso la applico:

```
threshold, max_accuracy, df_accuracy = threshold_from_optimal_accuracy(y_test,y_test_prob)
```

Adesso come esempio di prima mi sono creato una funzione che crea tre grafici:

```
def plot_metric_precision_decision_curve(df,threshold,y_test, y_test_prob):
    from sklearn.metrics import precision_recall_curve
    import seaborn as sns
    plt.clf(), plt.cla(), plt.close()
    fig = plt.figure(constrained_layout=False, figsize=(16, 10))
    gs = gridspec.GridSpec(ncols=2, nrows=2, figure=fig)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    # plot curve cost
    df = df.sort_values(by=['threshold'])
    ax0.plot(df['threshold'], df['accuracy'],  marker='.')
    ax0.axvline(threshold, color='red', linestyle='--', label='Boundary')
    ax0.set_xlabel('threshold')
    ax0.set_ylabel('accuracy')
    ax0.set_title("threshold accuracy")
    # Matrice di Confusione
    y_test_pred  = [1 if x >= 0.5 else 0 for x in y_test_prob]
    cf = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cf, annot=True, cmap='Blues', fmt=".1f",ax=ax1)
    ax1.set_title("Matrice di Confusione", fontsize = 12)
    # Matrice di Confusione con thresholds Min
    y_test_pred = [1 if x >= threshold else 0 for x in y_test_prob]
    cf2 = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cf2, annot=True, cmap='Blues', fmt=".1f",ax=ax2)
    ax2.set_title("Matrice di Confusione con Optimal Threshold", fontsize = 12)

    plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/235171782-b45e503d-f01f-456b-acaf-5569b891c732.png)

 
Il grafico non è buono perché il modello fa schifo ,dovrebbe essere cosi

![image](https://user-images.githubusercontent.com/18244055/235171828-89d9d152-c61e-4acd-9b80-b56e12708366.png)


**CatBoost precision imbalanced classes**
https://stackoverflow.com/questions/54437646/catboost-precision-imbalanced-classes

Uso un CatBoostClassifier e le mie classi sono molto squilibrate. Ho applicato un parametro scale_pos_weight per tenerne conto. Durante l'allenamento con un set di dati di valutazione (test), CatBoost mostra un'elevata precisione nel test. Tuttavia, quando faccio previsioni sul test utilizzando un metodo di previsione, ottengo solo un punteggio di precisione basso (calcolato utilizzando sklearn.metrics).
Penso che questo potrebbe essere correlato ai pesi delle classi che ho applicato. Tuttavia, non capisco come un punteggio di precisione sia influenzato da questo.

```
params = frozendict({
    'task_type': 'CPU',
    'loss_function': 'Logloss',
    'eval_metric': 'F1', 
    'custom_metric': ['F1', 'Precision', 'Recall'],
    'iterations': 100,
    'random_seed': 20190128,
    'scale_pos_weight': 56.88657244809081,
    'learning_rate': 0.5412829495147387, 
    'depth': 7, 
    'l2_leaf_reg': 9.526905230698302
})

from catboost import CatBoostClassifier
model = cb.CatBoostClassifier(**params)
model.fit(
    X_train, y_train,
    cat_features=np.where(X_train.dtypes == np.object)[0],
    eval_set=(X_test, y_test),
    verbose=False,
    plot=True
)

model.get_best_score()
{'learn': {'Recall': 0.9243007537531925,
  'Logloss': 0.15892360013680026,
  'F1': 0.9416723809244181,
  'Precision': 0.9640191600545249},
 'validation_0': {'Recall': 0.914252301192093,
  'Logloss': 0.1714387314107052,
  'F1': 0.9357892623978286,
  'Precision': 0.9642642597943112}}

y_test_pred = model.predict(data=X_test)

from sklearn.metrics import balanced_accuracy_score, recall_score, precision_score, f1_score
print('Balanced accuracy: {:.2f}'.format(balanced_accuracy_score(y_test, y_test_pred)))
print('Precision: {:.2f}'.format(precision_score(y_test, y_test_pred)))
print('Recall: {:.2f}'.format(recall_score(y_test, y_test_pred)))
print('F1: {:.2f}'.format(f1_score(y_test, y_test_pred)))

Balanced accuracy: 0.94
Precision: 0.29
Recall: 0.91
F1: 0.44
```

Mi aspettavo di ottenere la stessa precisione dello spettacolo CatBoost durante l'allenamento, tuttavia non è così. Che cosa sto facendo di sbagliato?

Risposta:

L'impostazione predefinita use_weights è impostata su True , il che significa aggiungere pesi alle metriche di valutazione, ad es. Precision:**use_weights=True**, per lasciare che la tua calcolatrice di precisione sia uguale alla sua, cambia in Precision: use_weights=False
Inoltre, get_best_score fornisce il punteggio più alto sulle iterazioni, è necessario specificare quale iterazione utilizzare nella previsione. Puoi impostare **use_best_model=True** in model.fit per scegliere automaticamente l'iterazione.
La funzione di previsione utilizza una soglia standard di **0,5** per convertire le probabilità della previsione in un valore binario. Quando si ha a che fare con un problema sbilanciato, la soglia di 0,5 non è sempre il valore migliore, ecco perché sul test set si ottiene una scarsa precisione.
Per trovare una soglia migliore, catboost ha alcuni metodi che ti aiutano a farlo, come **get_roc_curve, get_fpr_curve, get_fnr_curve**. Questi 3 metodi possono aiutarti a visualizzare i tassi di vero positivo, falso positivo e falso negativo modificando la soglia di previsione.
Oltre a questi metodi di visualizzazione, catboost ha un metodo chiamato **select_threshold** che ti dà la soglia migliore ottimizzando una delle curve.

```
from catboost import CatBoostClassifier, Pool
from catboost.utils import get_roc_curve, select_threshold

train_data = [[1,4],
              [2,5],
              [4,3],
              [0,4]]
train_labels = [1,1,0,1]
catboost_pool = Pool(train_data, train_labels)

model = CatBoostClassifier(learning_rate=0.03)
model.fit(train_data, train_labels, verbose=False)
roc_curve_values = get_roc_curve(model, catboost_pool)

boundary = select_threshold(model, 
                            curve=roc_curve_values,  
                            FPR=0.01)
print(boundary)
0.506369291052
```