# Overfitting
In generale la prima cosa da fare è lavorare su alcuni parametri che riduco overfitting:
 
![image](https://user-images.githubusercontent.com/18244055/235181925-07aee76d-8979-4be0-8fa5-5b2451266c18.png)

Per ridurre overfitting da molti articoli che delle tecnice per ridurlo sono:
* **CatBoost riduce overfitting** 
* **Ridurre i numeri di n_estimators(numero di alberi) grazie a early_stopping**
* **Potresti avere molti dati nel train e pochi nel test**
* **Migliori parametri (se vedi anche nei parametri di LightGBM ci sono dei parametri per ridurlo)**
* **Selezionare le features(ridurre le feature) (lo vedi nella sezione selezione migliori features)**

**CatBoost riduce overfiitting**
Se si verifica un overfitting, CatBoost può interrompere l'allenamento prima di quanto dettato dai parametri dell'allenamento. Ad esempio, può essere interrotto prima che venga costruito il numero di alberi specificato. Questa opzione è impostata nei parametri di partenza.

**Overfitting Detector**
Un'altra caratteristica interessante di CatBoost è il rilevatore di overfitting integrato. CatBoost può interrompere l'allenamento prima del numero di iterazioni che abbiamo impostato, se rileva un overfitting. ci sono due rilevatori di overfitting implementati in CatBoost
* Old_type possibili valori
* * IncToDec
* * Iter

* Iter è l'equivalente dell'arresto anticipato in cui l'algoritmo attende n iterazioni poiché un miglioramento del valore di perdita di convalida prima di interrompere le iterazioni.
* Per 'Iter': smette di creare un nuovo albero quando la differenza tra il numero di iterazione corrente e l'ultimo numero di iterazione ottimale è stata maggiore della soglia, puoi impostare la soglia usando il parametro 'od_wait' come od_wait=40.

* IncToDec è più leggermente coinvolto. Prende un percorso leggermente complicato tenendo traccia del miglioramento dell'iterazione della metrica dopo l'iterazione e anche uniforma la progressione utilizzando un approccio simile al livellamento esponenziale e imposta una soglia per interrompere l'allenamento ogni volta che il valore livellato scende al di sotto di esso.
* Per 'IncToDec': interrompe la creazione di un nuovo albero quando la modifica della metrica di perdita è inferiore a una soglia, puoi specificare la soglia utilizzando il parametro 'od_pval' come od_pval=0.01.

  
``` 
   params = {'loss_function':'Logloss', # objective function
            'eval_metric':'AUC', # metric
            'verbose': 10, # output to stdout info about training process every 200 iterations
            'random_seed': SEED,
    #'early_stopping_rounds': 200,
            'cat_features': cat_features,
            'od_type':'Iter', # overfit detector
            'od_wait': 40
            }
    cbc_1 = CatBoostClassifier(**params)
    cbc_1.fit(X_train, y_train, 
              eval_set=[(X_test, y_test)],
            use_best_model=True, 
            plot=True)
```

Ho messo 'od_wait': 40
 
![image](https://user-images.githubusercontent.com/18244055/235183158-2b356b5f-00a4-471c-95a4-b17ddd46bc99.png)

Se vedi il log è arrivato fino a 363 Iterazioni ,anche se vedi 360,ben 40 iterazioni dopo che Auc sul test non migliora 323
Se mettevo 'od_wait': 50

![image](https://user-images.githubusercontent.com/18244055/235183202-d1ec6397-84da-4c5e-9210-ddbe4b3260c8.png)
 
Se vedi il log è arrivato fino a 487 Iterazioni,anche se vedi 480,ben 50 iterazioni dopo che Auc sul test non migliora 437.
Ho notato che se metto 'n_estimators':99999 o 'iterations': 99999 sono uguali in catboost con gli stessi parametri di prima

![image](https://user-images.githubusercontent.com/18244055/235183256-6bbfd851-df24-401e-adcd-183a5ebc6951.png)
 

Crescono tanto i numero di alberi ma dal punto di vista delle performance non migliora molto da 0.731 a 0.734 . Inoltre la creazione dell’albero ci ha messo molto più tempo.

Se printo AUC test e Train

![image](https://user-images.githubusercontent.com/18244055/235183303-e6c9aa29-af90-4179-b292-7c88b133aa12.png)


Ho un po’ di overfitting ma contento.

Se non metti questi parametri ma fai un modello normale
```
    params = {'loss_function':'Logloss', # objective function
            'eval_metric':'AUC', # metric
            'verbose': 200, # output to stdout info about training process every 200 iterations
            'random_seed': SEED,
            'cat_features': cat_features,
            'iterations' : 99999,
            'early_stopping_rounds':100
            }
    cbc_1 = CatBoostClassifier(**params)
    cbc_1.fit(X_train, y_train, 
              eval_set=[(X_test, y_test)],
            use_best_model=True, 
            plot=True
            )
```
![image](https://user-images.githubusercontent.com/18244055/235184054-9cec4ddd-e418-48c0-b456-2c86f48c1e24.png)

Sul log ti da in detector dell’overfitting
 
Questo però non ha stoppato la creazione di nuove iterazioni ma ti dice che hai avuto un overfitting.
Infatti se faccio auc train e test ho:
 
![image](https://user-images.githubusercontent.com/18244055/235184096-b57d008a-f505-4e4a-9aa2-6b95d8c3a34b.png)

Posso utilizzare in CatBoost anche **early_stopping**
```
params = {'loss_function':'Logloss', # objective function
        'eval_metric':'AUC', # metric
        'verbose': 10, # output to stdout info about training process every 200 iterations
        'random_seed': SEED,
        'early_stopping_rounds': 40,
        'cat_features': cat_features,
        }
cbc_1 = CatBoostClassifier(**params)
cbc_1.fit(X_train, y_train, # data to train on (required parameters, unless we provide X as a pool object, will be shown below)
        eval_set=[(X_test, y_test)],
        use_best_model=True, # True if we don't want to save trees created after iteration with the best validation score
        plot=True, # True for visualization of the training process (it is not shown in a published kernel - try executing this code)

        )
```
Ho messo 40 vuol dire che stoppa la crescita dell’albero se sul test set non aumentano le prestazione dopo 40 iterazioni

![image](https://user-images.githubusercontent.com/18244055/235184993-ec81121c-68a7-43d9-ae19-541c74e04c01.png)
 
Come vedi la migliore iterazione è la 323 si è fermato dopo 40 iterazioni in cui non è migliorato AUC sul test set

Questo si legge:

![image](https://user-images.githubusercontent.com/18244055/235185071-3b9fed85-13ff-45bf-b129-b1ee41ade9ef.png)

Ho dalla 320 alla 330 iterazione la migliore è la 323.

## Ridurre i numeri di n_estimators(numero di alberi) grazie a early_stopping
L’**early_stopping** è un approccio per addestrare modelli complessi di machine learning per evitare l'overfitting.Funziona monitorando le prestazioni del modello in fase di training su un set di dati di test separato e interrompendo la procedura di training una volta che le prestazioni sul set di dati di test non sono migliorate dopo un numero fisso di iterazioni di training.
Evita l'**overfitting** tentando di selezionare automaticamente il punto di flesso in cui le prestazioni sul set di dati di test iniziano a diminuire mentre le prestazioni sul set di dati di addestramento continuano a migliorare quando il modello inizia a overfittare.
La misura della performance può essere la funzione di perdita che viene ottimizzata per addestrare il modello (come la perdita logaritmica) o una metrica esterna di interesse per il problema in generale (come l'accuratezza della classificazione).
"**early_stopping**" si riferisce all'arresto del processo di addestramento se le prestazioni del modello su un determinato set di convalida non migliorano per diverse iterazioni consecutive, mettento early_stopping_rounds=100 se per 100 iterazioni consecutive la metrica sul validation set non migliora si stoppa la costruzione di ulteriori alberi ciò vuol dire che se non aumenta la performance della metrica che hai messo nel validation set dopo ulteriori 100 alberi si ferma. 

![image](https://user-images.githubusercontent.com/18244055/235187600-ef89ce6e-cfb4-4524-8031-253af2e11977.png)

In effetti se vedi il log la mifgliore performace l’ho avurto alla 5.169 iterazione è andato avanti per altre 100 iterazioni, non si è migliorato è si è stoppato.
Come vedi anche dal grafico 

![image](https://user-images.githubusercontent.com/18244055/235187656-dfd9bf05-2a8a-4a95-ba43-82f43e417961.png)
 
Si è fermato a 5.169.

**Potresti avere molti dati nel train e pochi nel test**
Di solito quell oche faccio è prendere il train set l’75% dei dati e il test set il 25%
```
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=42, stratify = y)
```
 
![image](https://user-images.githubusercontent.com/18244055/235187809-2bf63063-dcd8-4f7a-b554-923526f4010c.png)

Ho avuto un AUC del 70.3%
Ho provatoa fare 50 e 50 percento training set e test set
```
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.50, random_state=42, stratify = y)
```
Ho ottenuto come **AUC :73.6%** sul test set
 
![image](https://user-images.githubusercontent.com/18244055/235187949-7efd59dd-6153-4441-ba3d-498c81182e49.png)


**Migliori parametri** 
Vediamo un esempio in cui utilizzi iperopt e si elimina overfitting .E’ un esempio completo di Classificazione con lightGBM:
qui hai il git:https://github.com/Rakeshsuku/Medium-Blog/blob/master/Tree_SHAP_UCI_Credit_Card_Default.ipynb
La prima cosa che faccio è caricare il Dataset ,importante carica già i tipi delle colonne:
```
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from hyper opt import hp, fmin, tpe, rand, pyll, STATUS_OK, STATUS_FAIL, Trials, space_eval
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import shap
import math
import gc
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

cat_vars = ['SEX', 'EDUCATION', 'MARRIAGE'] + ['PAY_'+str(x) for x in [0, 2, 3, 4, 5, 6]]
int_vars = ['AGE','default payment next month']
float_vars = ['LIMIT_BAL'] + ['BILL_AMT'+str(x) for x in range(1, 7)] + ['PAY_AMT'+str(x) for x in range(1, 7)]
dtypes = {col : 'category' for col in cat_vars}
for col in int_vars:
    dtypes[col] = 'int32'
for col in float_vars:
    dtypes[col] = 'float32'

df = pd.read_excel('/Users/GaetanoMauro/Downloads/default of credit card clients.xls', header=[1], index_col=None, dtype=dtypes)
df.drop(columns= ['ID'], inplace= True)
```
![image](https://user-images.githubusercontent.com/18244055/235188157-53e5aab2-0c83-4c04-bd26-c7ef0870d935.png)
 
Prima cosa plotto la variabile target
```
# Distribution of the Target variable.
sns.countplot(df['default payment next month'])
plt.savefig("target.png")
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/235188242-12c5139c-404d-44d6-94f3-9955cf0762c9.png)
 
Vedo se ci sono variabili con missing:
```
print(df.info())
```

![image](https://user-images.githubusercontent.com/18244055/235188317-e5174f2a-1b45-4d6c-8eb6-4676e43286b5.png)
 

Non ci sono missing.Importante come vedi mette le variabili categoriche come tipo **category** per lightGBM
Adesso plottiamo prima le variabili categoriche vs la variabile target

```
def trim_axs(axs, N):
    """little helper to massage the axs list to have correct length..."""
    axs = axs.flat
    for ax in axs[N:]:
        ax.remove()
    return axs[:N]

cat_vars = [var for var in cat_vars if var !=  'default payment next month']
ncols = 3
nrows = int(math.ceil(len(cat_vars)/ncols))
f, axs = plt.subplots(nrows, ncols, figsize=(15, 4*nrows), constrained_layout=True)
axs = trim_axs(axs, len(cat_vars))
f.suptitle('Catagorical Variables')
for ax, var in zip(axs, cat_vars):
    sns.countplot(df['default payment next month'], hue=df[var], ax=ax)
    ax.set_title(var)
plt.savefig("category.png")
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/235188428-2f315f0b-2c3f-4d2f-a187-e819b6d28aed.png)

**Importante** come vedi hai delle variabili categoriche le PAY_O ,PAY_” eccetera che assumono valori negativi
In base alla documentazione di LightGBM nel collegamento sottostante, il parametro categorical_feature (per le funzionalità categoriche) afferma che **"Tutti i valori negativi nelle funzionalità categoriche verranno trattati come valori mancanti".**
Una cosa importe Vediamo che le colonne PAY_* hanno valori che vanno da -2 a 8. Poiché lightgbm considera tutti i valori negativi come valori mancanti, aggiungiamo 3 a questi valori per rendere l'intervallo da 1 a 11.

```
for col in ['PAY_'+str(x) for x in [0, 2, 3, 4, 5, 6]]:
    df[col] = (df[col].astype('int') + 3).astype('category')
df.head()
```
e adesso riplotto ,cioè alla fine ho sommato +3 ai valori delle variabili

```
def trim_axs(axs, N):
    """little helper to massage the axs list to have correct length..."""
    axs = axs.flat
    for ax in axs[N:]:
        ax.remove()
    return axs[:N]

cat_vars = [var for var in cat_vars if var !=  'default payment next month']
ncols = 3
nrows = int(math.ceil(len(cat_vars)/ncols))
f, axs = plt.subplots(nrows, ncols, figsize=(15, 4*nrows), constrained_layout=True)
axs = trim_axs(axs, len(cat_vars))
f.suptitle('Catagorical Variables')
for ax, var in zip(axs, cat_vars):
    sns.countplot(df['default payment next month'], hue=df[var], ax=ax)
    ax.set_title(var)
plt.savefig("category2.png")
plt.show()
```
 
![image](https://user-images.githubusercontent.com/18244055/235188650-91d0b158-5f24-4ddf-8f19-681a72ea0eda.png)

come vedi adesso per la variabili PAY_0 ecc non ho valori negative.
Se avessi voluto rimappare le varibili categoriche con dei valori si usa map

```
X_test_disp = X_test.copy()
X_test_disp.SEX = X_test_disp.SEX.map({1: 'M', 2: 'F'})
X_test_disp.EDUCATION = X_test_disp.EDUCATION.map({1: 'Grad School', 2: 'University', 3: 'High School', 4: 'Others', 5: 'Unk_5', 6: 'Unk_6', 0: 'Unk_0'})
X_test_disp.MARRIAGE = X_test_disp.MARRIAGE.map({1: 'Married', 2: 'Single', 3: 'Others', 0: 'Unk_0'})
for var in ['PAY_'+str(x) for x in [0, 2, 3, 4, 5, 6]]:
    X_test_disp[var] = X_test_disp[var].map({2: 'Paid', 4: '1 mnth', 5: '2 mnths', 6: '3 mnths', 7: '4 mnths', 8: '5 mnths', 9: '6 mnths',
                                             10: '7 mnths', 11: '8 mnths', 3: 'Unk_0', 1: 'Unk_-1', 2: 'Unk_-2'})

# Adesso vediamo le variabili continue:
def trim_axs(axs, N):
    """little helper to massage the axs list to have correct length..."""
    axs = axs.flat
    for ax in axs[N:]:
        ax.remove()
    return axs[:N]
num_vars = int_vars + float_vars

ncols = 3
nrows = int(math.ceil(len(num_vars)/ncols))
f, axs = plt.subplots(nrows, ncols, figsize=(15, 3*nrows), constrained_layout=True)
axs = trim_axs(axs, len(num_vars))
f.suptitle('Numerical Variables')
for ax, var in zip(axs, num_vars):
    for val in df['default payment next month'].unique():
        sns.kdeplot(df.loc[df['default payment next month'] == val, var], shade=True, ax=ax, label=val);
    ax.set_title(var)
plt.savefig("numeriche.png")
plt.show()
```

![image](https://user-images.githubusercontent.com/18244055/235188842-10b1717d-c12d-4128-86de-efb3eecb05e6.png)
 
Adesso si fa prima un modello lightGBM di base.Dividiamo in train e test:

```
y = df['default payment next month']
df = df.drop('default payment next month',axis=1)
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=42, stratify = y)
dtrain = lgb.Dataset(X_train, label=y_train, categorical_feature='auto')
dtest = lgb.Dataset(X_test, label=y_test, categorical_feature='auto')
# specify your configurations as a dict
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
    'lambda_l1': 1,
    'lambda_l2': 1,
    'seed': 100
}
gbm = lgb.train(params,
                dtrain,
                num_boost_round=100,
                verbose_eval=100,
                valid_sets=[dtest, dtrain],  # eval training data
                )

y_pred = gbm.predict(X_test)
print(f'AUC ROC for the baseline model: {roc_auc_score(y_test, y_pred)}')
```

**Importante** come vedi forse è più veloce nell’esecuzione mette il train ed il test in un format lightGbm.
![image](https://user-images.githubusercontent.com/18244055/235189028-5b2ee09e-9f0d-469b-ae7c-92e31ca72d8c.png)

 
Come vedi c’è un po’ di overfitting.
Adesso vediamo le vriabili più importanti:

```
f, axs = plt.subplots(1, 2, figsize=(18, 5))
lgb.plot_importance(gbm, importance_type='gain', title='Feature Importance(gain)', ax=axs[0])
lgb.plot_importance(gbm, importance_type='split', title='Feature Importance(split)', ax=axs[1])
plt.savefig("variabili_piu_importanti.png")
plt.show()
```
![image](https://user-images.githubusercontent.com/18244055/235189087-c4bef02c-a28c-4722-b6a2-c46239cbbf73.png) 


Adesso applichiamo hiperopt per scegliere i migliori parametri
Ecco la parte degli iperopt e dopo il migliori paramtri vengono applicati al modello lgtgbm

```
space4lgb = {
    'learning_rate': hp.uniform('learning_rate', 0.0001, 0.5),
    'num_leaves': pyll.scope.int(pyll.scope.maximum(hp.qlognormal('num_leaves', 4.5, 1, 1), 2)),
    'bagging_fraction': hp.uniform('bagging_fraction', 0.5, 1),
    'feature_fraction': hp.uniform('feature_fraction', 0.5, 1),
    'feature_fraction_bynode': hp.uniform('feature_fraction_bynode', 0.5, 1),
    'min_data_in_leaf': pyll.scope.int(pyll.scope.maximum(hp.qlognormal('min_data_in_leaf', 4.5, 1, 1), 3)),
    'max_cat_to_onehot': pyll.scope.int(hp.quniform('max_cat_to_onehot', 4, 10, 1)),
    'lambda_l1': hp.lognormal('lambda_l1', 3, 2),
    'lambda_l2': hp.lognormal('lambda_l2', 3, 2),
    'max_bin': pyll.scope.int(pyll.scope.maximum(hp.qlognormal('max_bin', 6.5, 1, 1), 10)),
}
pyll.stochastic.sample(space4lgb)

default_params = {'boosting_type': 'gbdt',
                  'objective': 'binary',
                  'num_boost_round': 100,
                  'metric': 'auc',
                  'categorical_feature': 'auto',
                  'valid_sets': None,
                  'bagging_seed': 100,
                  'verbose': 0,
                  'seed': 100
                  }

def hyperopt_lgb_train(params):
    params = {**default_params, **params}
    num_boost_round = params.pop('num_boost_round')
    valid_sets = params.pop('valid_sets')
    bst = lgb.train(params, dtrain, num_boost_round, valid_sets = valid_sets)
    return_dict = {'loss': -roc_auc_score(y_test, bst.predict(X_test)),
                   'status': STATUS_OK
                   }
    print(return_dict)
    return return_dict

hyperopt_lgb_train(pyll.stochastic.sample(space4lgb))

trials = Trials()
best = fmin(hyperopt_lgb_train, space4lgb, algo=tpe.suggest, max_evals=3000, trials=trials)

# applico i migliori parametri ad un modello lightgbm
# i paramtri di default non cambiano

default_params = {'boosting_type': 'gbdt',
                  'objective': 'binary',
                  'num_boost_round': 100,
                  'metric': 'auc',
                  'categorical_feature': 'auto',
                  'valid_sets': None,
                  'bagging_seed': 100,
                  'verbose': 0,
                  'seed': 100
                  }
params = {**default_params, **space_eval(space4lgb, best)}
del params['valid_sets'], params['num_boost_round']
print(params)
## Retraining the lgb model with best parameters:
gbm = lgb.train(params,
                dtrain,
                num_boost_round=1000,
                verbose_eval=10,
                valid_names=['eval', 'train'],
                valid_sets=[dtest, dtrain],  # eval training data
                early_stopping_rounds = 50
                )

y_pred = gbm.predict(X_test)
print(f'AUC ROC for the baseline model: {roc_auc_score(y_test, y_pred)}')
```

Questi sono i migliori parametri scelti più quelli base
 
![image](https://user-images.githubusercontent.com/18244055/235189252-317c37f0-5f66-4926-ba8b-22df3fe43c9d.png)
![image](https://user-images.githubusercontent.com/18244055/235189282-6b94f5ca-5f56-465f-beee-30a92dd6d009.png)

 
Come vedi si è abbassato AUC del train e alzato un pochino quello del Test da 0.77 a 0.78

# Feature importance

Per vedere le prime 20 variabili più importanti

``` 
df = deals_perimeter_enh.filter((F.col('reference_date_m')>='2021-01-01') & (F.col('reference_date_m')<='2021-12-31'))\
                        .drop(*['ndg', 'reference_date_m'])

df_Pandas = df.toPandas()
y = df_Pandas['fl_churn_in_next4M_6M']
X = df_Pandas.drop('fl_churn_in_next4M_6M',axis=1)


params = {
    'boosting_type': 'rf',
    'n_estimators': 50,
    'bagging_freq': 1,
    'bagging_fraction': 0.8
}

clf = lgb.LGBMClassifier(**params).fit(X, y)

feature_imp = pd.DataFrame({'Value':clf.feature_importances_,'Feature':X.columns})
plt.figure(figsize=(20, 10))
sns.set(font_scale = 2)
sns.barplot(x="Value", y="Feature", data=feature_imp.sort_values(by="Value", ascending=False)[:20])
plt.title('LightGBM Features Importance')
plt.tight_layout()
plt.show()
return spark.createDataFrame(feature_imp)
```    

![image](https://user-images.githubusercontent.com/18244055/235590826-ec8f1afb-d6cb-476e-b231-c318833b6591.png)


Plotta le prime 20 feature importanti

# Interpretabilità dei modelli
## Grafico Shap

Una volta creato il grafico globale di shap:

![image](https://user-images.githubusercontent.com/18244055/235591685-b3b547a6-b3b2-4318-aa5a-11f3bc4f1c5c.png)

Ad esempio vedi che tot_afi_ultimo_l1m ,shap dice che al diminuire delle afi aumenta la probabilià di acquistare un prestito ,ma c’è una soglia sotto la quale aumenta tale probabilità.

Scelgo le prime variabili:

``` 
FEATURE_NAMES = {
    'totale_afi_ultimo_l1m': 'Afi',
    'eta': 'Eta',
    'numero_prestiti_estinti': 'Prestiti Estinti',
    'n_rateizzazioni_l12m': 'Rateizzazioni',
    'numero_prestiti_caricarti': 'Prestiti richiesti',
    'all_trans_cc_prelievoatm_L6M_a': 'Prelievi ATM',
    'trans_cc_pos_versamenti_l6m_avg': 'Versamenti'
}
``` 

ecco il codice totale:

``` 
import pandas as pd
import shap
import numpy as np

FEATURE_NAMES = {
    'totale_afi_ultimo_l1m': 'Afi',
    'eta': 'Eta',
    'numero_prestiti_estinti': 'Prestiti Estinti',
    'n_rateizzazioni_l12m': 'Rateizzazioni',
    'numero_prestiti_caricarti': 'Prestiti richiesti',
    'all_trans_cc_prelievoatm_L6M_a': 'Prelievi ATM',
    'trans_cc_pos_versamenti_l6m_avg': 'Versamenti'
}

def shap_thresholds(train_explainability):
    train_explainability = train_explainability

    reasons = list(FEATURE_NAMES.keys())
    shap_reasons = [f'{c}_shap' for c in reasons]

    df = train_explainability.select(*reasons, *shap_reasons).toPandas()
    df[df[shap_reasons] < 0] = 0
    
    shap_thresholds = []
    trends = []
    min_impacts = []
    opt = ()
    opt_cols = []

    for col, shap_col in zip(reasons, shap_reasons):
        # positiv eshap values for shap_col
        pos_shap = df[df[shap_col] > 0]

        # quantiles definition on positive shap valus for shap_col
        pos_shap['q'] = pd.qcut(pos_shap.loc[:, shap_col], 10, labels=False)
        # index of elements in quantiles group chosen
        min_impacts_index = list(pos_shap[pos_shap['q']==0].index)
        max_impacts_index = list(pos_shap[pos_shap['q']==9].index)
        median_impacts_index = list(pos_shap[pos_shap['q']==4].index)

        # values of elements in quantiles group chosen
        min_impacts_val = df[df.index.isin(min_impacts_index)].loc[:, col].values
        max_impacts_val = df[df.index.isin(max_impacts_index)].loc[:, col].values
        median_impacts_val = df[df.index.isin(median_impacts_index)].loc[:, col].values

        # take the median (not considering nan) of each group of quantiles
        min_impacts_values = np.nanmedian(min_impacts_val)
        max_impacts_values = np.nanmedian(max_impacts_val)
        median_impacts_values = np.nanmedian(median_impacts_val)
       
        if ((median_impacts_values > max_impacts_values) & (median_impacts_values > min_impacts_values)) | ((median_impacts_values < max_impacts_values) & (median_impacts_values < min_impacts_values)):
            print('mmmmmmmmmm NOT GOOD')
            print(min_impacts_values, median_impacts_values, max_impacts_values)
        else:
            print(min_impacts_values, median_impacts_values, max_impacts_values)
       
        if max_impacts_values >= min_impacts_values:
            trend = 'gt'
        else:
            trend = 'lt'
            
        # print(f'{trend.upper()}: {min_impacts_values}  ----->  {max_impacts_values}\n')
        shap_thresholds.append(median_impacts_values)
        
        trends.append(trend)
        opt = opt + (median_impacts_values, trend, FEATURE_NAMES[col])
        opt_cols = opt_cols + [col + '_th', col + '_trend', col + '_label']
    
    return pd.DataFrame(list((opt,)), columns=opt_cols)
``` 

ecco cosa ottengo:

![image](https://user-images.githubusercontent.com/18244055/235592609-b24a0936-c720-46dd-8405-3f943eada10c.png)

**Lt stà per minore ,quindi sotto gli 827 euro hai più probabilità di ricevere prestito**

![image](https://user-images.githubusercontent.com/18244055/235592670-e600d84b-8ef7-4119-97b8-2b32a5425b2d.png)

In questo caso chi ha più di un prestito estinto ha più probabilità di fare uno nuovo(gt è maggiore)

## Grafici Locali

Possiamo analizzare ogni singola osservazione come ha lavorato il modello esempio per la prima osservazione con i force plot. *La prima cosa da fare è calcolarsi le medie delle variabili numeriche:*

``` 
print(X_train.mean())
``` 

![image](https://user-images.githubusercontent.com/18244055/235593341-8342b285-1180-48f4-989f-4c86ec9d7826.png)


faccio il grafico per la prima osservazione del dataset di X_Test

``` 
def shap_plot(ind):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    # visualize the first prediction's explanation
    shap.force_plot(explainer.expected_value, shap_values[ind,:], X_test.iloc[ind,:],show=False, matplotlib=True)
    plt.tight_layout()
    plt.savefig('temp.png')
    plt.close()
    return None

shap_plot(0) #0 è il primo record se vuoi puoi mettere quale record vuoi
``` 

* **red**: positive impacts on the prediction
* **blue**: negative impacts on the prediction

![image](https://user-images.githubusercontent.com/18244055/235593508-3deb9a01-b385-40ff-81b4-b093ba085572.png)

il base value che è circa 21,83 è la media della variabile target prevista dal modello

```
yhat = model.predict(X_test)
print(yhat.mean())
```
![image](https://user-images.githubusercontent.com/18244055/235598872-701b6614-8007-48f1-a983-e0e1092e9d1a.png)

che è più o meno il valore che ho ottenuto nel grafico ,mentre 23.35 è il valore previsto per questo ndg che è ind=0 .

Posso vedere un po’ meglio facendo il grafico waterfoll sempre per lo stesso ndg 0 ,zero è indice prima osservazione.Per questo grafico devi usare Explainer invece di TreeExplainer.Se vedi i valori sono uguali a quelli di prima con TreeExplainer:

```
bar,ax = plt.subplots(figsize=(40,20))
explainer = shap.Explainer(model,X_test)
shap_values = explainer(X_test)
shap.plots.waterfall(shap_values[0], show=False) # For the first observation
plt.tight_layout()
plt.savefig('waterfall.png')
plt.close()
```

![image](https://user-images.githubusercontent.com/18244055/235600495-9d9e2ae7-f1ba-42f2-94be-e0c6ffebbf1c.png)

Quindi per questo ndg ,per questa prima osservazione il modello prevede un valore maggiore della media prevista la media E(F(X)) = 22.16 mentre il valore previsto per questo ndg è f(X) = 23.35. Posso avere anche un grafico simile cosi:

```
explainer = shap.Explainer(model, X_test)
shap_values = explainer(X_test)
#shap.plots.bar(shap_values,  show=False)
shap.plots.bar(shap_values[0], show=False)
plt.tight_layout()
plt.savefig('local.png')
plt.close()
```
![image](https://user-images.githubusercontent.com/18244055/235602323-eaba3d56-ec23-40ae-b3f7-fb19ae7dabef.png)

ti da l’impatto non hai i valori delle singole variabili per quel ndg,osservazione.

Adesso faccio il grafico della decima osservazione dell X_test

```
bar,ax = plt.subplots(figsize=(40,20))
explainer = shap.Explainer(model,X_test)
shap_values = explainer(X_test)
shap.plots.waterfall(shap_values[10], show=False) # For the first observation
plt.tight_layout()
plt.savefig('waterfall_10.png')
plt.close()
```

![image](https://user-images.githubusercontent.com/18244055/235604845-21967f37-6c90-477e-ba8f-251158812e2e.png)

Adesso analizziamo un attimo cosa è successo .I valori mei delle variabili:

![image](https://user-images.githubusercontent.com/18244055/235604895-8b88254c-44e3-41fa-bab0-2d5722264010.png)

Ricordati il modello ti dice che per valori minori mediamente bassi di LSTAT avrai un valore alto della variabile target se metto i due grafici ottenuti prima per le due osservazioni:

![image](https://user-images.githubusercontent.com/18244055/235604959-c936f7b7-7e6a-4dad-a19a-e59b1b8afa59.png) ![image](https://user-images.githubusercontent.com/18244055/235604991-064fb425-f628-44af-b1fd-03aeb1c95867.png)

Osserva bene nel primo caso il primo ndg aveva LSTAT pari a 7,34 che è molto più basso bella media della variabile ,come vedi porta il valore previsto a 23.35 ,mentre per il secodo ndg LSTAT è pari a 20.62 è più alto della media ,in questo caso il valore previsto è 5.987.

## Skope-rules

Per utilizzare skope-rules ti devi importare la seguente libreria in Foundry:

![image](https://user-images.githubusercontent.com/18244055/235608941-6f7ba453-586b-4910-b764-10897a5aecdc.png)

Ti crea un modello in cui ti dice le regole di split che sono state applicate:

```
from skrules import SkopeRules

# non ci devono essere missing 
trainingData = trainingData.fillna(0).toPandas().set_index('customer_key')
trainingData =trainingData.drop('professione',axis =1)

clf = SkopeRules(max_depth_duplication=None,
                n_estimators=30,
                precision_min=0.2,
                recall_min=0.01,
                feature_names=trainingData.columns)

l =  trainingData.copy()
X = trainingData
y =X.pop(LABEL)


for idx, species in enumerate(l.label):
    clf.fit(X, y == idx)
    rules = clf.rules_[0:3]
    print("Rules for iris", species)
    for rule in rules:
        print(rule)
    print()
    print(20*'=')
    print()

```
![image](https://user-images.githubusercontent.com/18244055/235609049-1babb2dd-6e38-4b11-b36e-23b4d4d91c04.png)

Ti da tipo le regole di un albero.


## Partial Dependence Plots

I grafici di dipendenza parziale mostrano l'effetto marginale tra la target prevista da un modello di apprendimento automatico e un insieme di features. La dimensione dei limiti del set di funzionalità di destinazione è generalmente uno o due. Le caratteristiche di destinazione sono solitamente scelte tra le caratteristiche più importanti. Un diagramma di dipendenza parziale può catturare relazioni lineari, monotone e complesse tra la variabile target e le caratteristiche di interesse.

La dipendenza parziale funziona marginalizzando l'output del modello di apprendimento automatico sulla distribuzione delle caratteristiche la cui funzione di dipendenza parziale dovrebbe essere tracciata, in modo che la funzione mostri la relazione tra quelle caratteristiche e il risultato previsto. Emarginando sulle altre caratteristiche del modello, otteniamo una funzione che dipende solo dalle caratteristiche specificate e dalle sue interazioni.


```
from matplotlib import pyplot as plt
from pdpbox import pdp, get_dataset, info_plots
from sklearn.ensemble.partial_dependence import partial_dependence, plot_partial_dependence
# import machine learning algorithms
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

bg_color = (0.5, 0.5, 0.5)

sns.set(rc={"font.style":"normal",
            "axes.facecolor":bg_color,
            "axes.titlesize":20,
            "figure.facecolor":bg_color,
            "text.color":"black",
            "xtick.color":"black",
            "ytick.color":"black",
            "axes.labelcolor":"black",
            "axes.grid":False,
            'axes.labelsize':10,
            'figure.figsize':(10.0, 10.0),
            'xtick.labelsize':10,
            'ytick.labelsize':10})
sns.set_style("whitegrid")
my_model = GradientBoostingClassifier()
my_model.fit(X=train_X, y=train_y)
# Here we make the plot
my_plots = plot_partial_dependence(my_model ,       
                                   features=[0,1, 2,3,4,5], # column numbers of plots we want to show
                                   X=train_X,            # raw predictors data.
                                   feature_names=['age','cp', 'thalach','ca','chol','sex'], # labels on graphs
                                   grid_resolution=10) # number of values to plot on x axis
plt.show()
```

![image](https://user-images.githubusercontent.com/18244055/235609279-b9bd9488-b267-49b5-88ae-fd93aa7e486e.png)


## Grafico Mio Shap

```
def plot_prob_progression(x, y, x_intervals=7, use_quartiles=False,\
                          xlabel=None, ylabel=None, title=None, model=None, X_df=None, x_col=None,\
                         mean_line=False, figsize=(12,6), x_margin=0.01):
    sns.set_style("white")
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
    ax0.set_ylabel('Probability', fontsize=15)
    ax0.set_xlabel('')
    ax0.grid(b=True, axis='x', which='minor', color='w', linestyle=':')
    #ax0.set_xticks([], [])
    ax0.margins(x=xh_margin)
    if mean_line:
        ax0.axhline(y=xy_df.y.mean(), c='red', linestyle='dashed', label="mean")
        ax0.legend()
    sns.histplot(xy_df, x="x", stat='probability', bins=np.arange(x_bin_cnt+1)-0.5, ax=ax1)
    ax1.set_ylabel('Observations', fontsize=15)
    ax1.set_xlabel(xlabel, fontsize=15)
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

# Analisi Relazione Probabilità Variabili

## Grafico Probabilità variabili

Un grafico interessante una volta calcolata la probabilità del modello è vedere come si distribisce la probabilità vs una variabile .Ad esempio per un modello di Davide una volta applicato il modello e calcolata la probabiltà ho visto la distribuzione della probabilit per la variabile .In questo caso è una variabile categorica,ma nulla ti vieta di crearti delle classi per le variabili continue e fare lo stesso grafico.
Le due variabili sono corte che è la variabile contua e **MODEL_PROBABILITY**

![image](https://user-images.githubusercontent.com/18244055/235610201-c6d54398-35a2-40f6-ae63-fc6fad73b7b1.png)

Come vedi chi ha Solo_Altre_finanziarie ha una probabilità maggiore di comprare una carta.
Importante con questo grafico nche se il numero di chi ha Solo_Altre_finanziarie è basso lo proporziona, quindi puoi confrontare le due distribuzioni.

## Grafico probabiltà variabili prima e dopo.

Un altro grafico che puoi fare è vedere le probabilità di una variabile cambiano prma e dopo modello .Il grafico lo hai già visto nell’analisi delle variabili continue, ho dovuto modificare il codice . Mi porto una volta fatto il modello le predizioni del modello.
Questo è il nuovo codice:

```
def plot_prob_progression(x, y, y2, x_intervals=7, use_quartiles=False, \
                          xlabel=None, ylabel=None, title=None, model=None, X_df=None, x_col=None, \
                          mean_line=False, figsize=(12,6), x_margin=0.01):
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
        xy_df1 = pd.DataFrame({'x': x,'y': y, 'pre':'Premodello'})
        xy_df2 = pd.DataFrame({'x': x,'y': y2,'pre':'Posmodello'})

    probs_df = xy_df1.groupby(['x']).mean().reset_index()
    probs_df['pre'] = 'Premodello'
    probs_df2 = xy_df2.groupby(['x']).mean().reset_index()
    probs_df2['pre'] = 'Post_modello'
    probs_df = probs_df.append(probs_df2)
    probs_df = pd.merge(plot_df, probs_df, how='left', on='x').fillna(0)

    sns.set()
    x_bin_cnt = len(x_bins)
    l_width = 0.933
    r_width = 0.05
    w, h = figsize
    wp = (w-l_width-r_width)/9.27356902357
    xh_margin = ((wp-(x_margin*2))/(x_bin_cnt*2))+x_margin
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=figsize, \
                                   gridspec_kw={'height_ratios': [3, 1]})
    if title is not None:
        fig.suptitle(title, fontsize=21)
        plt.subplots_adjust(top = 0.92, bottom=0.01, hspace=0.001, wspace=0.001)
    else:
        plt.subplots_adjust(top = 0.99, bottom=0.01, hspace=0.001, wspace=0.001)
    ax0.minorticks_on()
    sns.lineplot(data=probs_df, x='x', y='y', hue='pre' ,ax=ax0)
    ax0.set_ylabel('Probability', fontsize=10)
    ax0.set_xlabel('')
    ax0.grid(b=True, axis='x', which='minor', color='w', linestyle=':')
    #ax0.set_xticks([], [])

    ax0.margins(x=xh_margin)
    if mean_line:
        ax0.axhline(y=xy_df1.y.mean(), c='red', linestyle='dashed', label="mean pre modello")
        ax0.axhline(y=xy_df2.y.mean(), c='blue', linestyle='dashed', label="mean pos modello")
        ax0.legend()
    sns.histplot(xy_df1, x="x", stat='probability', bins=np.arange(x_bin_cnt+1)-0.5, ax=ax1)
    ax1.set_ylabel('Observations', fontsize=10)
    ax1.set_xticklabels(xlabel, rotation = 45, ha="right",fontsize=7)
    ax1.set_xlabel(xlabel, fontsize=10)
    ax1.xaxis.set_major_locator(plticker.MultipleLocator(base=1.0))
    ax1.set_xticklabels(['']+list(x_bins))
    ax1.margins(x=x_margin)
    plt.savefig("variabili.png", dpi=200)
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

e poi richiamo la funzione:

```
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt 
import matplotlib.ticker as plticker

def unnamed_1_1_1_3_1_1( outTest):
    df = outTest\
        .select("label","pred",'numero_mesi_erogazione_last_pp').toPandas()
    plot_prob_progression(df.numero_mesi_erogazione_last_pp, df.label,df.pred,use_quartiles=True, xlabel='numero_mesi_erogazione_last_pp',title='Probability of numero_mesi_erogazione_last_pp', mean_line=True)
    plt.tight_layout()
    plt.show()
    return None
```

![image](https://user-images.githubusercontent.com/18244055/235610600-77b18238-9ade-40c7-bdd7-68682536b966.png)

Come vedi le probabilità post modello per la variabile numero_mesi_erogazione_last_pp sono quasi flat,non va bene ,però tieni conto che in un modello sblanciato come questo la soglia degli 1 e 0 l’ho messa a 0,5.con la scelta migliore della soglia vedi se cambia qualcosa.
Puoi fare il grafico comunque del solo post:

![image](https://user-images.githubusercontent.com/18244055/235610652-1755ad87-e9b3-4d86-a291-a96af14fd856.png)


Ti sembra diverso a quello sopra ma non è cosi ,su è schiacciato se vedi la probabilità va da 0.001 a 0.005
Su hai scale più ampie vai da 0.01 a 0.08.

## Grafico Pdp

Importante devi valorizzare i **missing** altrimenti ti va in Errore.Ti devi importare la libreria **pdpbox**.Le colonne devono essere le stesse su cui è stato sviluppato il modello e nel caso hai fatto delle trasformazion.
Da modello le due varibili più importanti sono:

![image](https://user-images.githubusercontent.com/18244055/235615452-d4d1644e-c0c8-49ef-8877-1addd1b783f7.png)

Adesso vedo l’interazione delle  duie varibili:

```
import lightgbm as lgb
import numpy as np
from pdpbox import pdp, info_plots
import pdpbox 
import matplotlib.pyplot as plt
df = get_schema2(complete_2019_distinct_df).drop('modello_di_riferimento','customer_key','dt_riferimento','privacy_profilazione').fillna(0)

df = df.toPandas()
schema = get_schema(df)
df = df.astype(schema, copy=False)
y = df['label']
df = df.drop('label',axis=1)
print(df.info())

features = ['numero_mesi_erogazione_last_pp', 'importo_rata _last_pp']
inter1 = pdp.pdp_interact(
    model=base_model_1[0].model, dataset=df, model_features=df.columns, features=features)
fig, axes = pdp.pdp_interact_plot(
    pdp_interact_out=inter1, feature_names=features, plot_type='contour', x_quantile=False, plot_pdp=False
)

plt.tight_layout()
plt.show()
return None
```

**usi anche il modello.**

![image](https://user-images.githubusercontent.com/18244055/235615603-8954ee4d-f82b-4829-b406-09adf7af6667.png)

Più il colore è chiaro più probabilità hai di comprare un prestito.Come vedi a chi è stao erogato un prestito da meno di 20 mesi ed ha una rata bassa ha una probabilità più alta di fare un compact è circa 0.094 che il 9,4%.
Adesso lo faccio per importo_erogato_last_pp e numero_mesi_erogazione_last_pp

![image](https://user-images.githubusercontent.com/18244055/235615656-434e9f5a-86f5-4ee2-9b30-6acd8275a481.png)

Più il colore è chiaro più probabilità hai di comprare un prestito.In questo caso è il giallo se vedi chi ha un prestito erogato da meno di 20 mesi ed importo basso ha una probabilità maggiore 0.096,cioè il 9,6% di.chi ha un prestito erogato da meno di 20 mesi ed importo fino a 14.000 parte verde e gialla ha un probabilità maggiore di 0.092.
Adesso faccio con il Tan_last_pp con numero mesi_erogazione_last_pp

![image](https://user-images.githubusercontent.com/18244055/235615707-10c7421c-f234-40f0-97a0-24afa319ceb9.png)

Come vedi la più alta probabilità è tra 6,7 e 7 e numero di presititi erogati da poco hai una probailità > del 9,4%
Prova a crearti nel caso una varibile di iterazione clienti con tan>6,2 e tan <7.0 e numero_meri_erogazione_last_pp <20 e vedi se questa variabile è importante.

Un altro grafico simile è questo:

```
def pdp_1_1(base_model_1, complete_2019_distinct_df):
    from sklearn.model_selection import train_test_split
    import lightgbm as lgb
    import numpy as np
    from pdpbox import pdp, info_plots
    import pdpbox 
    import matplotlib.pyplot as plt
    df = get_schema2(complete_2019_distinct_df).drop('modello_di_riferimento','customer_key','dt_riferimento','privacy_profilazione').fillna(0).toPandas()
    features = ['numero_mesi_erogazione_last_pp', 'tan_last_pp']
    fig, axes, summary_df = info_plots.target_plot_interact(
        df=df, features=features,
        feature_names=features, target='label')
    plt.tight_layout()
    plt.show()
    return None
    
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

![image](https://user-images.githubusercontent.com/18244055/235615810-1efde31d-4910-4e3d-9fbf-12384a352a5a.png)


Dove hai i pallini bpiù blue è dove hai la maggiore probabilità Se vedi bene è identico al grafico di prima ,per le due variabili.
Un grafico simile è con le probabilità:

```
features = ['numero_mesi_erogazione_last_pp', 'tan_last_pp']
    inter1 = pdp.pdp_interact(
        model=base_model_1[0].model, dataset=df, model_features=df.columns, features=features)
    fig, axes = pdp.pdp_interact_plot(
        pdp_interact_out=inter1, feature_names=features, plot_type='grid', x_quantile=False, plot_pdp=False
    )

```

Cambia solo risetto al primo grafico **plot_type='grid'**

![image](https://user-images.githubusercontent.com/18244055/235616544-eb56b5d6-e78c-491f-8818-0ebf60a41042.png)

## PDP per variabili categoriche

Inoltre meglio trasformare le variabili categoriche in numeroche perché cosi puoi utilizzare i grafici **pdp_interaction che accetta solo variabili numeriche.**
Vediamo un esempio:
Nel mio dataframes del modello dei prestiti compact ho diverse variabili categoriche ,provo a trasformarne una e creare un modello e dopo il grafico pdp_interaction. 
Trasformo la variabile tipo_attività:

![image](https://user-images.githubusercontent.com/18244055/235616718-7de83ecf-ca37-4def-9557-25172bba3411.png)

Utilizzo la trasformazione **LabelEncoder** di Sklearn

```
from sklearn.preprocessing import LabelEncoder
df = df.toPandas()
# Define catboost encoder
encode_columns = ['tipo_attivita']
le = LabelEncoder()
df['tipo_attivita_encod'] = le.fit_transform(df[encode_columns].values)
encode_map =df[['tipo_attivita','tipo_attivita_encod']].drop_duplicates()
```

Come vedi mi sono creato una nuova colonna **tipo_attivita_encod** che è tipo attività numerica, in più mi sono creato un dataframes encode_map che contiene i valori di tipo_attività e il relativo numero di decodifica.Questo dataframes mi servirà dopo per il grafico pdp ma lo posso salvare per poi applicare la stessa trasformazione sull’application dataset.
Questo in tutti I modelli che usi LightGBM,CatBosst e XGBoost. Se però devi far e un grafico pdp devi lasiarla numerica come tipo e non metterla acategory Altrimento non funziona.

Applico il modello:

```
    schema = get_schema(df)
    df = df.astype(schema, copy=False)
    y = df['label']
    df = df.drop(['label','tipo_attivita'],axis=1)
     
    
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=42, stratify = y)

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
        'seed': 10
    }
    model = lgb.LGBMClassifier()
    model.set_params(**params) 
    model.fit(X_train, y_train,eval_set=[(X_train, y_train), (X_test, y_test)], early_stopping_rounds=100)
```
Adesso mi creo un grafico pdp_interaction con la variabile trasformata tipo_attività_encod e una variabile tipo **'tan_last_pp'**

```
encode_map = encode_map.set_index('tipo_attivita_encod').to_dict()['tipo_attivita']
features = ['tan_last_pp','tipo_attivita_encod']
inter1 = pdp.pdp_interact(
    model=model, dataset=df, model_features=df.columns, features=features)
fig, axes = pdp.pdp_interact_plot(
    pdp_interact_out=inter1, feature_names=features, plot_type='contour', x_quantile=False, plot_pdp=False
)
axes['pdp_inter_ax'].set_yticklabels([encode_map.get(col) for col in axes['pdp_inter_ax'].get_yticks()])
plt.tight_layout()
plt.show()
```

**Importante**

```
encode_map = encode_map.set_index('tipo_attivita_encod').to_dict()['tipo_attivita']
```
mi mappa I valori numerici ai nomi categorici della variabili, cosi insieme a:

```
axes['pdp_inter_ax'].set_yticklabels([encode_map.get(col) for col in axes['pdp_inter_ax'].get_yticks()])
```

avrò come valori sul grafico i valori originali della categoria:

![image](https://user-images.githubusercontent.com/18244055/235623197-4c31eab7-1041-4006-9fe6-5ec4f4dc586c.png)

# Valutazione Modello
## Metriche di valutazione
* **LogLoss**
* **Metriche basate sulla Matrice di confusione**
> * Accuracy
> * Precision, Recall, F-score

## LogLoss

Log Loss è la più importante metrica di classificazione basata sulle probabilità. È difficile interpretare i valori grezzi di log-loss, ma il log-loss è comunque una buona metrica per confrontare i modelli. Per ogni dato problema, un valore di **log-loss più basso significa previsioni migliori**.Un modello perfetto ha una logloss uguale a 0. La logloss va aldilà dell’AUC ed è particolarmente adatto per **dati squilibrati**
Per un modello binario, la log loss viene calcolata utilizzando la seguente formula, se voglio calcolarlo per ogni singola osservazione

![image](https://user-images.githubusercontent.com/18244055/235631373-4a0973c2-0a5e-4884-ab5b-668a99ce32e5.png)

Nel tuo modello hai Actual Class e la p che è la probailità che ti restituisce il modello

![image](https://user-images.githubusercontent.com/18244055/235632493-b03f7527-825d-4231-9ac4-585801fa9022.png)


La log-loss è 0.110
Un modello con abilità perfetta ha un punteggio di **log-loss pari a 0**. In altre parole, il modello prevede la probabilità di ciascuna osservazione come valore effettivo.
Ciò che il punteggio di perdita logaritmica è per un problema di classificazione, **l'errore quadratico medio (MSE) è per un problema di regressione**. Entrambe le metriche indicano quanto sono buoni o cattivi i risultati della previsione indicando quanto sono lontane le previsioni dai valori effettivi.

![image](https://user-images.githubusercontent.com/18244055/235634424-7642a919-fc8d-4d29-9301-210d76d19c18.png)

** Plottare la Curva della Logloss
Prima di tutto mettiti due dataset di valutazione:

```
model.fit(X_train, y_train, eval_set=[(X_val, y_val),(X_train,y_train)], early_stopping_rounds=200)
```

Di default la metrica usata nella classificazio e in LightGBM è la logloss

```
from sklearn.metrics import confusion_matrix,accuracy_score, roc_curve, auc
import matplotlib.pyplot as plt 
import lightgbm as lgb
import numpy as np 
import seaborn as sns
sns.set_style("white")

def valutazione_1(Splittraintest, TrainModel):
    models = TrainModel[0].model
    lgb.plot_metric(models,metric='binary_logloss')
    plt.title('Lightgbm logloss')
    plt.show()

    return None
```

il mio **TrainModel** è il modello salvato con **Foundry_ML**:

![image](https://user-images.githubusercontent.com/18244055/235636382-e2945cdf-6517-490f-9e0d-8fca4abe49d9.png)

Come vedi la logloss scende ,l’ottimo se hai un valore tra trin e validation molto vicini ed la logloss vicina a 0.
Qui ha fatto il modello più di 3500 alberi n_estimators e hai ottenuto sul validation set una logloss superiore a 0.45

## Metriche basate sulla Matrice di confusione

Le principali metriche per Valutare un modello di classificazione si basano sulla matrice di confusione.Naturalmete dato che la predizione si basa su un valore di solito >0.5, la scelta di questo valore influisce sulla matrice di confusione e sulle Metriche.

![image](https://user-images.githubusercontent.com/18244055/235637686-f1a4d472-dfe7-46e7-9ba6-3719b0338444.png)

In **sklearn** puoi avere la matrice di confusine 

```
from sklearn.metrics import confusion_matrix
confusion_matrix(y_true, y_pred)
```
![image](https://user-images.githubusercontent.com/18244055/235637978-c23ee484-c462-4d3c-8591-b215c241b3d7.png)

Posso mettere un parametri normalize, nel caso di prima era **None** di defaul
normalize{'true', 'pred', 'all'}, default=None

```
confusion_matrix(y_true, y_pred,normalize='true')
```
![image](https://user-images.githubusercontent.com/18244055/235638746-efa52725-bfb3-4634-b253-dd04e54ee6f1.png)

Mi da la percentuale di riga

```
confusion_matrix(y_true, y_pred,normalize='pred')
```

![image](https://user-images.githubusercontent.com/18244055/235649632-c6794b9b-4005-45e8-b7f9-b37a98b01f95.png)

Mi dal la percentuale di colonna

```
confusion_matrix(y_true, y_pred,normalize='all')  
```

![image](https://user-images.githubusercontent.com/18244055/235650077-582d0bd3-cc43-450a-b126-439f6af876cc.png)

Mi da le percentuali sul totale

**Metriche di Valutazione**

![image](https://user-images.githubusercontent.com/18244055/235652203-f8462c3c-9718-4406-935a-6f49f033dfc3.png)

### Accuracy

![image](https://user-images.githubusercontent.com/18244055/235652238-5628bc9f-8c07-4891-b7c2-0058ad38fdc5.png)

È il totale dei valori correttamente predetti vs il totale dei casi.E’ un valore compreso tra 0 e 1 di solito si legge in percentuale. Se il risultato è 55% vuol dire che il modello è accurato al 55% nel fare una previsione corretta. 

**Non è una misura adeguata per classi sbilanciate:**

Ad esempio, considera che nel nostro set di addestramento sono presenti il 98% di campioni di classe 0 e il 2% di campioni di classe 1. Quindi il nostro modello può ottenere facilmente una precisione di addestramento del 98% semplicemente prevedendo ogni campione di addestramento appartenente alla classe 0.Quando lo stesso modello viene testato su un set di test con il 60% di campioni di classe 0 e il 40% di campioni di classe 1, l'accuratezza del test scenderebbe al 60%. La precisione della classificazione è ottima, ma ci dà la falsa sensazione di raggiungere un'elevata precisione.Il vero problema sorge quando i costi di errata classificazione dei campioni di classi minori sono molto elevati. Se abbiamo a che fare con una malattia rara ma fatale, il costo della mancata diagnosi della malattia di una persona malata è molto più alto del costo dell'invio di una persona sana a più esami.

In **sklearn** puoi avere l’accurancy:

```
from sklearn.metrics import accuracy_score
accuracy_score(y_true, y_pred)
```

**Problema con dati Sbilanciati**

Ho esempio un numero di 0 pari al 90%.Potrei ottenere esempio una delle tre matrici di confusione:

![image](https://user-images.githubusercontent.com/18244055/235652538-d6f826bd-6d13-4f9f-95fe-22829a317fd1.png)

**Tutte e tre hanno un’accurancy = 0.90.**

### Precision, Recall, F-score

**Precision anche detta specificità **

![image](https://user-images.githubusercontent.com/18244055/235653298-9a7ba8c6-78ab-4c01-bb3c-3a454f51441f.png)

Calcola la percentuale dei Positivi previsti corretti sui Positivi previsti corretti e Falsi Positvi.Ti dice la percentuale se lo leggi in percentuale degli 1 corretti su tutti gli 1 previsti.
In sklearn

```
from sklearn.metrics import precision_score
precision_score(y_true, y_pred)
```

**Recall detto anche sensitiity**

![image](https://user-images.githubusercontent.com/18244055/235653889-bcee8302-7f5f-4d79-acfa-9df9b5869039.png)

Calcola la percentuale tra Positivi previsti corretti su Positivi previsti corretti e i Positivi non previsti (falsi negativi)
In sklearn

```
from sklearn.metrics import recall_score
recall_score(y_true, y_pred)
```

E’ un valore che varia da 0 a 1 più è alto è meglio è.Vuol dire che ha predetto tutti gli 1


**F-score**

![image](https://user-images.githubusercontent.com/18244055/235654177-463b040f-f8f7-48e5-846e-da526595e3da.png)

È la media armonica tra precision e recall.E’ la metrica da utilizzare per valutare classi sbilanciate.Più è alto come indice meglio è.
In sklearn

```
from sklearn.metrics import f1_score
f1_score(y_true, y_pred)
```

**Grafico**

Una volta fatto un modello come output restituisciti la label e le probabilità
Hai questa funzione:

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

Adesso in imput dai 

```
def unnamed_5(outTest):
    df = outTest\
        .select("label","prob").toPandas()
    binary_performances(df["label"],df["prob"])
    return None
```

![image](https://user-images.githubusercontent.com/18244055/235654660-890ddc7e-3ae4-43f1-a16c-8ae93a6f343c.png)


# Probabilità odds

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

# Regressione Logistica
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











