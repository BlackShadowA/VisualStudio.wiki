
Lavorare con Array in Pyspark

In questo documento cercherò di trattare i metodi per lavorare con gli Array.
Al momento ho visto tre metodi:

* Lavorare direttamente con l’array.
* Trasformando array in pandas Series o numpy Array
* Avere in output Array di Array
* Usare delle funzioni di Python @pandas_udf –al momento non ho sviluppato

Vedrò :

* Prima parte come lavorare con gli elementi degli array ,entrare nell’array
* Seconda parte restituire un singolo valore dell’array ,esempio la somma degli elementi
* Terza parte usare pandas Series o numpy Array ,mi sa comunque posso usare di tutto
* Quarta parte Array di Array di output.

Ricorda solo una cosa che il secondo metodo dovrebbe essere un po’ più lento, ma nel caso devi fare delle cose complicate usa anche questo metodo.
Esistono anche una serie di modi per operare con gli Array che trovi nella documentazione Pyspark.
Mi creo un dataframens con una colonnna di tipo Array:

```
from pyspark import SparkContext
from pyspark.sql import SQLContext
from pyspark.sql import Row

sc = SparkContext()
spark = SQLContext(sc)

df = sc.parallelize([Row(name='Joe',scores=[1.0,2.0,3.0]),
Row(name='Mary', scores=[3.0]),
Row(name='Olivia', scores=[4.0,7.1])]).toDF()
df.show()

sc.stop()
```

![image](https://user-images.githubusercontent.com/18244055/231369207-e6e4cad1-ec47-4c9a-93ff-c712daf645cc.png)

vediamo il tipo:

```
df.printSchema()
```

![image](https://user-images.githubusercontent.com/18244055/231369428-12f8a2e9-5ef3-4c59-a51f-a1b46b47f511.png)

La colonna scores è di tipo array.



