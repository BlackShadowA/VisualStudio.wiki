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


df = SplitTrainTest.agg(F.mean('label_2m').alias('snap_ratio'))
