# Algoritmi di Classificazione
## 1.Regressione Logistica
### Probabilità odds

Nel modello Dynamic ho  per il train = 1

![image](https://user-images.githubusercontent.com/18244055/235655194-c262442a-494e-4910-83aa-521380182760.png)

Se faccio 39.001/4.122.594 = **0.0094**, quindi ho una probabilità dello **0,9** percento che l’evento si verifichi.
Adesso faccio una regressione logistica classica semplice, faccio solo uno scaler delle variabili e metto tutti i missing a 0.

```
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OrdinalEncoder
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
import numpy as np

variabili_categoriche =[nome for nome, tipo in Splittraintest.dtypes if tipo =='string']
cols_drop =['professione', 'customer_key','numero_prestiti_caricarti','numero_prestiti_estinti','numero_prestiti_rifiutati'] + variabili_categoriche
df = Splittraintest.drop(*cols_drop).fillna(0)

train_df = df.filter("train == 1")
target = train_df.groupby('label').agg(F.count("*").alias('n'))
target.show()

df = train_df.toPandas()
X_train = df
y_train = X_train.pop('label')

# scala sempre con la logistic regression
num_columns = [nome for nome, tipo in train_df.dtypes if nome !='label']
ct = make_column_transformer(
    (MinMaxScaler(), num_columns),
    (StandardScaler(), num_columns),
    remainder='passthrough'
)

X_train = ct.fit_transform(X_train)
clf = LogisticRegression(solver='liblinear', max_iter=3000)
clf.fit(X_train, y_train)
y_train_predict_proba = clf.predict_proba(X_train)[:, 1]
print(np.mean(y_train_predict_proba))
```

Come vedi printo la media delle probabilità restituite dalla regressione logistica **print(np.mean(y_train_predict_proba))**

![image](https://user-images.githubusercontent.com/18244055/235843439-0c758016-2561-47d4-8ced-8a190082c811.png)

Come vedi ha dato una probabilità media uguale a quella dell’evento.
**Importante:** in questo dataset ho che l’evento target ha come probabilità dello 0,9% dei casi, in altri mesi potrei avere altro come incidenza del fenomeno se però applico questo modello mi darà come media 0.9%.
Mi sono fatto restituire la probabilità

```
df['probability'] = y_train_predict_proba
return spark.createDataFrame(df)
```

va da 0 a valori 0.99

![image](https://user-images.githubusercontent.com/18244055/235843643-3d9edccb-fad5-42de-81eb-5987bc2c333f.png)

I valori più bassi sono:

![image](https://user-images.githubusercontent.com/18244055/235843675-9bcde8e8-1fcc-4188-92b8-f1d3115d6656.png)

Se vedi è e-225 devi metterci 225 zeri prima del 6.
Adesso utilizzo LightGBM ,dato che per usare early_stopping devo crearmi un datset di validation divido in:

```
X_train, X_val, y_train, y_val = train_test_split(df, y, test_size=0.25, random_state=42, stratify = y)
```

Adesso vedo l’incidenza della variabile target sul train_set

```
print(y_train.value_counts()) 
```

![image](https://user-images.githubusercontent.com/18244055/235844039-a00c329c-318c-42d6-9229-2cea20dafa2e.png)

Se faccio 32.525/3.403.434 = **0.0095** che è più o meno lo stesso di prima visto che o stratificato per y
Se costruisco un modello LighrGBM in modalità random forest e mi faccio printare la media della probabiltà:

```
    model = lgb.LGBMClassifier(
        class_weight='balanced',
        boosting_type= 'rf',
        learning_rate=0.01,
        n_estimators=15000,
        subsample=1 - np.e**-1,
        subsample_freq=1,
        importance_type='gain',
    )

    printd('Fitting model...')
    model.fit(X_train, y_train, eval_set=(X_val, y_val), eval_metric='auc', early_stopping_rounds=150)
    
    proba_train = model.predict_proba(X_train)[:, 1]
    print(f'Predict Proba mean train = {np.mean(proba_train)}')
```

![image](https://user-images.githubusercontent.com/18244055/235844217-c3c16fce-a14d-41a3-aff1-be224b6b3a4b.png)

Come vedi è 0.40 che non è l’incidenza della variabile target come prima.
Se non uso **class_weight='balanced'**:

![image](https://user-images.githubusercontent.com/18244055/235844303-4fe8719c-4cfc-448d-a137-355ad63f3d64.png)

È il 3% comunque diverso dall’incidenza della variabile target.

Per lo più utilizziamo Random Forest per la classificazione e otteniamo l'output come classe. Tuttavia, molte volte siamo più interessati a conoscere la probabilità di ottenere quella classe piuttosto che solo la classe, ma durante l'interazione con diversi Data Scientist ho osservato che la maggior parte di loro non sa nemmeno come vengono calcolate le probabilità in Random Forest.

### Regressione Logistica
https://stats.oarc.ucla.edu/other/mult-pkg/faq/general/faq-how-do-i-interpret-odds-ratios-in-logistic-regression/
**La regressione logisitica è come una regressione lineare solo che per ottenere delle probabilità comprese tra 0 e 1 si fa una trasformazione all’output**
Si consideri un modello con caratteristiche x1, x2, x3 … xn. La variabile target binaria indicata con Y, che può assumere i valori 0 o 1.Sia p la probabilità di Y = 1, possiamo denotarla come p = P(Y=1).La relazione matematica tra queste variabili può essere indicata come:

![image](https://user-images.githubusercontent.com/18244055/235845007-5d8b5fef-fed8-4824-b830-5ca86e17d5fa.png)

dove  l’inverso del logaritmo è l’esponenziale:

![image](https://user-images.githubusercontent.com/18244055/235845169-480903b2-8cbf-41c7-ab4d-196133ab0fd3.png)

**p/1-p** vengono anche detti **odds**.
i paramtri che bo e b1 finali sono quelli che rendono minima la loss.
La loss è fondamentalmente l'errore nel nostro valore previsto. In altre parole è una differenza tra il nostro valore previsto e il valore effettivo. Useremo la funzione di perdita L2 per calcolare l'errore. Teoricamente puoi usare qualsiasi funzione per calcolare l'errore. Questa funzione può essere suddivisa in:

![image](https://user-images.githubusercontent.com/18244055/235845712-0226cf33-5c93-4bd7-960c-fefc0becb0ae.png)

Ora che abbiamo l'errore, dobbiamo aggiornare i valori dei nostri parametri per ridurre al minimo questo errore. È qui che avviene effettivamente "l'apprendimento", poiché il nostro modello si sta aggiornando in base all'output precedente per ottenere un output più accurato nel passaggio successivo. Quindi ad ogni iterazione il nostro modello diventa sempre più accurato. Useremo l'algoritmo di discesa del gradiente per stimare i nostri parametri. Un altro algoritmo comunemente usato è la stima della massima verosimiglianza.
Potresti sapere che la derivata parziale di una funzione al suo valore minimo è uguale a 0. Quindi la **discesa del gradiente** utilizza fondamentalmente questo concetto per stimare i parametri o i pesi del nostro modello riducendo al minimo la funzione di perdita. Fare clic qui per una spiegazione più dettagliata su come funziona la discesa in pendenza.Per semplicità, per il resto di questo tutorial assumiamo che il nostro output dipenda solo da una singola caratteristica x. Quindi possiamo riscrivere la nostra equazione come:

**From probability to odds to log of odds**

Tutto parte dal concetto di probabilità. Diciamo che la probabilità di successo di qualche evento è 0,8. Allora la probabilità di fallimento è 1 – .8 = .2. Gli odds di successo sono definite come il rapporto tra la probabilità di successo e la probabilità di fallimento. Nel nostro esempio, gli odds di successo sono .8/.2 = 4. Vale a dire che gli odds di successo sono 4 a 1. Se la probabilità di successo è .5, cioè il 50-50% di probabilità, allora il le probabilità di successo sono 1 a 1.
La trasformazione da probabilità a odds è una trasformazione monotona, il che significa che le probabilità aumentano all'aumentare della probabilità o viceversa. La probabilità varia da 0 a 1.Gli odds variano da 0 e l'infinito positivo. Di seguito è riportata una tabella della trasformazione da probabilità a odds e abbiamo anche tracciato per l'intervallo di p minore o uguale a .9.

![image](https://user-images.githubusercontent.com/18244055/235846338-631fb4a1-6bf4-4648-baf5-ee13f7b97923.png)

0.001001 è dato p è la probabilità di successo 0.001 la probabilità di insuccesso è data da 1-0.001 = 0.999 gli odds abbimao detto sono il rapporto tra probabilità di successo / probabilità di insuccesso 0.001/0.999 = **0.001001.**

![image](https://user-images.githubusercontent.com/18244055/235846538-80c4a64c-e4be-4e63-9c57-a0b81a599268.png)

La trasformazione da odds a log of odds è la trasformazione log (in statistica, in generale, quando usiamo log quasi sempre significa logaritmo naturale). Anche in questo caso si tratta di una trasformazione monotona. Vale a dire, maggiore è l’odds, maggiore è il log dell’odds e viceversa. La tabella seguente mostra la relazione tra probabilità, probabilità e log delle probabilità. Abbiamo anche mostrato il grafico delle probabilità log contro le probabilità.

![image](https://user-images.githubusercontent.com/18244055/235846568-2be6e63c-1e7c-4070-b25f-3e8f942222f9.png)

per ottenere -6.906755 basta fare ln(0.001001)

![image](https://user-images.githubusercontent.com/18244055/235846595-d4a25ae9-dc3f-480b-b83f-5561d11c653a.png)


Perché trasformiamo la probabilità a log odds? Uno dei motivi è che di solito è difficile modellare una variabile con un intervallo ristretto, come la probabilità. Questa trasformazione è un tentativo di aggirare il problema dell'intervallo limitato. Mappa probabilità comprese tra 0 e 1 per log odds che vanno da infinito negativo a infinito positivo. Un altro motivo è che tra tutte le infinite scelte di trasformazione, il log odds è uno dei più facili da capire e interpretare. Questa trasformazione è chiamata trasformazione logit. L'altra scelta comune è la trasformazione probit, che non sarà trattata qui.

![image](https://user-images.githubusercontent.com/18244055/235846718-5af77f25-c92a-4cf2-a35b-38eaa09b346a.png)

il **logit** non sono altro che la trasformazione logodds:

![image](https://user-images.githubusercontent.com/18244055/235846780-99fbbb38-3d45-4fcf-9d11-2ec2fe1c820c.png)

La funzione logit assume tutti i valori reali da −∞ a +∞. 
Per ottenere un valore della probailità compreso te 0 e 1 si fa un ultimo passaggio

**Se chiamo con y la funzione logit che è uguale ai log loss**

![image](https://user-images.githubusercontent.com/18244055/235847246-cca04d44-d1b0-4966-88e3-01185d5d1816.png)

Per avere valori compresi tra 0 e 1 devo fare

![image](https://user-images.githubusercontent.com/18244055/235847486-8d67c187-8926-45d8-9bfc-880304aac87d.png)

viene chiamata funzione logistica e ti restituisce valori compresi tra 0 e 1 che poi come trovi nei libri spesso viene espressa come,facendo tutte le trasformazioni da logit è uguale a:


p = ![image](https://user-images.githubusercontent.com/18244055/235847556-3d5129a8-4173-4d9c-aed3-70f82f086106.png)

Questa viene chiamata **funzione logistica**
Applichiamo adesso una semplice regressione logistica con il solo intercept:

![image](https://user-images.githubusercontent.com/18244055/235847974-83c9f935-53e4-4543-85c2-29cad0f4b276.png)

![image](https://user-images.githubusercontent.com/18244055/235848089-426963d8-5de8-451c-96c3-5ee6e01b559f.png)

Ciò significa **log(p/(1-p)) = -1,12546**. Cos'è p qui? Si scopre che p è la probabilità complessiva di essere in classe lode ( hon = 1). Diamo un'occhiata alla tabella delle frequenze per l'hon(hon è la varibile target):

![image](https://user-images.githubusercontent.com/18244055/235848169-9a2502eb-40b9-493f-93c5-b1dee4ee0d8f.png)

Quindi p = 49/200 = .245. Gli odds sono .245/(1-.245) = .3245 e il log degli odds(logit) è log(.3245) = -1.12546. In altre parole, l'intercettazione dal modello senza variabili predittive è la probabilità logaritmica stimata di essere in classe con hon per l'intera popolazione di interesse. Possiamo anche trasformare in una probabilità: p = exp(-1.12546)/(1+exp(-1.12546)) = .245, se vogliamo.

**Con un sola variabile binaria**

Ora facciamo un ulteriore passo avanti aggiungendo al modello una variabile predittiva binaria, femmina. Scrivendolo in un'equazione, il modello descrive la seguente relazione lineare. 

![image](https://user-images.githubusercontent.com/18244055/235848495-a704cbcb-5d72-4c06-ba91-a7e655efc6de.png)

Prima di provare ad interpretare i due parametri sopra stimati, diamo un'occhiata al crosstab della variabile hon con female.

![image](https://user-images.githubusercontent.com/18244055/235848819-add6ab14-767f-4afd-8aea-64d8067f5ca3.png)


Nel nostro set di dati, quali sono le probabilità che un maschio sia nella classe hon e quali sono le probabilità che una femmina sia nella classe hon? Possiamo calcolare manualmente gli odds dalla tabella: per i maschi, le probabilità di essere nella classe a hon sono (17/91)/(74/91) = 17/74 = .23; e per le femmine, le probabilità di essere nella classe hon sono (32/109)/(77/109) = 32/77 = .42. Il rapporto tra la odds femminile e quella maschile è (32/77)/(17/74) = (32*74)/(77*17) = 1.809. Quindi le probabilità per i maschi sono da 17 a 74, le probabilità per le femmine sono da 32 a 77 e le probabilità per le femmine sono circa l'81% più alte delle probabilità per i maschi.
Ora possiamo mettere in relazione le probabilità per maschi e femmine e l'output della regressione logistica. L'intercetta di -1.471 è la quota di odds  per i maschi poiché il maschio è il gruppo di riferimento (femmina = 0). Usando gli odss che abbiamo calcolato sopra per i maschi, possiamo confermare questo: log(.23) = -1.47. Il coefficiente femminile è il log dell'odds ratio tra il gruppo femminile e quello maschile: log(1.809) = .593. Quindi possiamo ottenere l'odds ratio esponendo il coefficiente per la femmina. La maggior parte dei pacchetti statistici visualizza sia i coefficienti di regressione grezzi che i coefficienti esponenziali per i modelli di regressione logistica. La tabella seguente è stata creata da Stata.

![image](https://user-images.githubusercontent.com/18244055/235848860-6d919c0b-0a30-480a-9605-9e0252668e1a.png)


**Con una sola varibile continua**

Un altro semplice esempio è un modello con una singola variabile predittiva continua come il modello seguente. Descrive la relazione tra i punteggi di matematica degli studenti e le probabilità logistiche di essere in una classe con lode:

![image](https://user-images.githubusercontent.com/18244055/235849124-212e7bfa-b223-49f1-9de1-438e31d5641c.png)

In questo caso, il coefficiente stimato per l'intercettazione è la probabilità logaritmica di uno studente con un punteggio di matematica pari a zero in una classe con lode. In altre parole, la probabilità di essere in una classe con lode quando il punteggio di matematica è zero è exp(-9.793942) = .00005579. Queste probabilità sono molto basse, ma se osserviamo la distribuzione della variabile matematica, vedremo che nessuno nel campione ha un punteggio in matematica inferiore a 30. In effetti, tutti i punteggi dei test nel set di dati sono stati standardizzati attorno alla media di 50 e deviazione standard di 10. Quindi l'intercetta in questo modello corrisponde alle probabilità logistiche di essere in una classe lode quando la matematica è al valore ipotetico di zero.
Come interpretiamo il coefficiente per la matematica? Le stime del coefficiente e dell'intercetta ci danno la seguente equazione:

![image](https://user-images.githubusercontent.com/18244055/235849256-c0d496de-e98d-4380-bdc9-2df5fae20b20.png)

Fissiamo la matematica a un certo valore. Useremo 54. Quindi il logit condizionale di essere in una classe con lode quando il punteggio di matematica è tenuto a 54 è:

![image](https://user-images.githubusercontent.com/18244055/235849298-43a20593-13cb-413e-b114-efafd2f33f99.png)

Possiamo esaminare l'effetto di un aumento di un'unità nel punteggio di matematica. Quando il punteggio di matematica è 55, il logit condizionale di essere in una classe lode è:

![image](https://user-images.githubusercontent.com/18244055/235849340-bd41e3bc-2554-4940-9127-8ebac0899d18.png)

Prendendo la differenza delle due equazioni, abbiamo quanto segue:

![image](https://user-images.githubusercontent.com/18244055/235849387-494e7cce-dabb-4dcd-a6a8-42fd9f8b6320.png)

Possiamo dire ora che il coefficiente per la matematica è la differenza dei log odds. In altre parole, per un aumento di un'unità del punteggio matematico, la variazione prevista dei logodds è .1563404. che è il valore che ti è uscito prima nel modello
Possiamo tradurre questa modifica delle log odds in una modifica delle odds? In effetti, possiamo. Ricordiamo che il logaritmo converte la moltiplicazione e la divisione in addizione e sottrazione. Il suo inverso, l'esponenziazione converte l'addizione e la sottrazione in moltiplicazione e divisione. Se esponenziamo entrambi i membri della nostra ultima equazione, abbiamo quanto segue:

![image](https://user-images.githubusercontent.com/18244055/235849448-f990fa42-8429-4917-bf13-6277ff5b873e.png)

Ancora su altro un esempio lo trovi qui:
https://regenerativetoday.com/logistic-regression-model-analysis-visualization-and-prediction/


**Odds And Log Odds**
Per comprendere gli odds e il log odds , utilizzeremo la variabile di genere. Perché una variabile categoriale è appropriata per questo. Controlla la proporzione di maschi e femmine con malattie cardiache nel set di dati.

```
df["Sex1"] = df.Sex.replace({1: "Male", 0:"Female"})
c = pd.crosstab(df.Sex1, df.AHD)
c = c.apply(lambda x: x/x.sum(), axis=1)
```

AHD è la varibile target:

![image](https://user-images.githubusercontent.com/18244055/235849762-acf00df6-c64a-4902-95b1-2c78b16ad237.png)

Un modello di regressione logistica fornisce le "odds" di un evento. Ricorda che le "odds" sono la probabilità su una scala diversa. Ecco la formula:

Se un evento ha una probabilità di p, la probabilità di quell'evento è p/(1-p). Gli odds sono la trasformazione della probabilità. In base a questa formula, se la probabilità è 1/2, la "odds" è 1
Calcoliamo le "odds" di malattie cardiache per maschi e femmine.

```
c["odds"] = c.loc[:, 1] / c.loc[:, 0]
```

![image](https://user-images.githubusercontent.com/18244055/235849989-4dc38e73-1fb1-41c4-9230-e591e95716e9.png)


Gli odds mostrano che la probabilità che una donna abbia una malattia cardiaca è sostanzialmente inferiore rispetto a un maschio (32% contro 53%), il che riflette molto bene le probabilità. Gli odds ratio sono comuni da usare mentre si lavora con due gruppi di popolazione.

```
c.odds.Male / c.odds.Female
```

Il rapporto risulta essere 3,587, il che indica che un uomo ha una probabilità 3,587 volte maggiore di avere una malattia cardiaca.
Ricorda che una probabilità individuale non può essere calcolata da un rapporto dispari
Un'altra convenzione importante è lavorare con il log degli odds che sono gli odds in scala logaritmica. Ricordiamo che il punto neutro della probabilità è 0,5. Usando la formula per 'odds', gli odds per 0,5 è 1 e 'log-odds' è 0 (log di 1 id 0).
Nel nostro esercizio in cui gli uomini hanno maggiori possibilità di avere malattie cardiache, hanno "odds" comprese tra 1 e infinito. Allo stesso tempo, le "probabilità" che le donne hanno una maggiore probabilità di avere malattie cardiache è di 0 a 1.
Ecco il calcolo delle quote log:

```
c['logodds'] = np.log(c.odds)
```

![image](https://user-images.githubusercontent.com/18244055/235850369-a2fd6766-249f-4d5c-a4ae-0fda00c877f3.png)

Qui, i log-odds della popolazione femminile sono negative, il che indica che meno del 50% delle donne ha malattie cardiache. Log-odds dei maschi è positivo e poco più di 0, il che significa che più della metà dei maschi ha malattie cardiache.
Vediamo il riepilogo del modello utilizzando solo la variabile sex:

```
model = sm.GLM.from_formula("AHD ~ Sex1", family = sm.families.Binomial(), data=df)
result = model.fit()
result.summary()
```

![image](https://user-images.githubusercontent.com/18244055/235850476-9dd0ea15-afb6-4a96-91f9-8e8710daae78.png)

Questo risultato dovrebbe fornire una migliore comprensione della relazione tra la regressione logistica e le log-odds. Guarda i coefficienti sopra. Il coefficiente di regressione logistica dei maschi è 1,2722 che dovrebbe essere lo stesso delle log-odds dei maschi meno le log-odds delle femmine.

```
c.logodds.Male - c.logodds.Female
```

### Regressione Logistica in Pyspark
https://shihaojran.com/distributed-machine-learning-using-pyspark/

I Big Data non sono una novità al giorno d'oggi, e sono state create numerose piattaforme e applicazioni per sfruttare i Big Data. Apache Spark è una delle piattaforme più popolari per gestire il Machine Learning con Big Data.  Distribuendo implicitamente i dati in cluster, Spark permette agli sviluppatori di concentrarsi maggiormente sui loro compiti analitici senza preoccuparsi del parallelismo dei dati sotto il cofano. Per imparare come funziona Apache Spark e come costruire una pipeline ML distribuita, un cluster locale sul mio desktop è implementato con PySpark. In questo post, parlerò di come realizzare pipeline ML con PySpark e la sua funzionalità di calcolo parallelo automatizzato.

### 2.Xgboost
### 3.CatBoost