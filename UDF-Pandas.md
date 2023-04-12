# UDF Pyspark

Puoi utilizzare una funzione semplice senza UDF per agire su una colonna esempio:

```
def blank_as_null(x):
        return F.when(F.col(x) != "", F.col(x)).otherwise(None)


df = df. withColumn("impieghi_altre_finanziarie", blank_as_null("CODI_RAPP"))
```

in questo caso ho messo i blank a None 

* Esempio semplice di una UDF in cui hai una solo colonna su cui fare delle trasformazioni:

```
def scoredOne(column):
    
    if column < 20:
        return 20
    else:
        return 10

func_udf = udf(scoredOne,IntegerType())
finaleAll = trainingData.withColumn('Scored_Plus',func_udf(F.col('age4')))

finaleAll.show()
```
# puoi anche fare:
```
func_udf = F.udf(lambda x: 20 if x < 20 else 10, IntegerType())

finaleAll = finaleAll.withColumn('Scored_Plus2',func_udf(F.col('age4')))

finaleAll.show()
```

# o anche

```
randGen = lambda x: 20 if x < 20 else 10

udfRandGen = udf(randGen, IntegerType())
trainingData = padCustomer.withColumn("randIndex", udfRandGen(F.col('age4')))

trainingData.show()
```
*Udf che lavora su una colonna e un valore predefinto*

```
def f(x, h):
    return x + 100 + h
convert = udf(lambda x , y: f(x,y), IntegerType())

ll = ll.withColumn('app', convert(F.col('key'),F.lit(100)))
ll.show()
```

*UDF che lavora su più colonne:*
lavoro su tre colonne:

```
    def filter_transaction_type(transaction_type_cd, transaction_type_desc, legacy_origin_desc):
      if transaction_type_cd in transaction_type_cd_list and legacy_origin_desc != "CONSUMER FINANCE CARD":
        return True
      elif transaction_type_desc in transaction_type_desc_list and legacy_origin_desc == "CONSUMER FINANCE CARD":
        return True
      else:
        return False



.filter(F.udf(filter_transaction_type, BooleanType())(F.col("transaction_type_cd"), F.col("transaction_type_desc"), F.col("legacy_origin_desc")))
```


*udf applicata a collect_list:*

```
my_dict = {
    'customer_key': ['2280765901', '2280765901', '2280765901', '2280766201', '2280766201', '2280766401', '2280767701','2280765901', '2280765901', '2280765901', '2280766201', '2280766201', '2280766401', '2280767701'],
    'amount': [30, 90, 35, None, 20, 25, 35, 30, 90, 35, None, 20, 25, 35],
    'transaction': [20, 27, 27, 33, 18, 20, 35,20, 27, 27, 33, 18, 20, 35],
    'volume': [18, 90, 35, 150, 20, 250, 35,18, 90, 35, 150, 20, 250, 35],}
 
dataF = spark.createDataFrame(pd.DataFrame(my_dict))
dataF.show()

df = dataF.groupBy('customer_key').agg(
        F.collect_list('volume').alias('array_volume'),
        F.collect_list('transaction').alias('array_transazione'))
 
df.show()

from pyspark.sql.types import ArrayType
def somma_lista(x):
    lst = (pd.Series(x).rolling(window=3, center=True).mean().values).tolist()
    #clean = [u for u in lst if not np.isnan(u)]
    return lst

#def somma_(col):
#    return udf(lambda col :somma_lista(col),ArrayType(FloatType()))
   
somma = udf(lambda x :somma_lista(x),ArrayType(FloatType()))
#df2 = df.withColumn('somma_transazione', somma('transazione'))
#df2.show(truncate = False)

actual_df = df.select('customer_key', *[somma(F.col(col_name)).name(col_name) for col_name in df.columns if 'array_' in col_name])
actual_df.show(truncate =False)

# aggiungere tutte le colonne del df e rinominare ler 
lista = [col_name for col_name in df.columns]
print lista
actual_df2 = df.select( *df.columns + [somma(F.col(col_name)).name("all_{0}".format(col_name)) for col_name in df.columns if 'array_' in col_name])
actual_df2.show(truncate =False)
```

*Articolo sui tipi di ritorno delle (UDF)*
https://changhsinlee.com/pyspark-udf/
Ecco il problema: ho una funzione Python che scorre i miei dati, ma passare attraverso ogni riga del dataframe richiede diversi giorni. Se ho un cluster di elaborazione con molti nodi, come posso distribuire questa funzione Python in PySpark per accelerare questo processo - magari ridurre il tempo totale a meno di qualche ora - con il minimo lavoro?

In altre parole, come posso trasformare una funzione Python in una funzione definita dall'utente Spark o UDF? Spiegherò la mia soluzione qui.

Registering a UDF

Le UDF di PySpark funzionano in modo simile ai metodi pandas .map() e .apply() per le serie di pandas e i dataframes. Se ho una funzione che può utilizzare i valori di una riga nel dataframe come input, posso mapparla all'intero dataframe. L'unica differenza è che con UDF PySpark devo specificare il tipo di dati di output.
Ad esempio, creerò un dataframe PySpark da un dataframe pandas. 
```
# example data
df_pd = pd.DataFrame(
    data={'integers': [1, 2, 3],
     'floats': [-1.0, 0.5, 2.7],
     'integer_arrays': [[1, 2], [3, 4, 5], [6, 7, 8, 9]]}
)
df = spark.createDataFrame(df_pd)
df.printSchema()

root
 |-- floats: double (nullable = true)
 |-- integer_arrays: array (nullable = true)
 |    |-- element: long (containsNull = true)
 |-- integers: long (nullable = true)
 

df.show()


+------+--------------+--------+
|floats|integer_arrays|integers|
+------+--------------+--------+
|  -1.0|        [1, 2]|       1|
|   0.5|     [3, 4, 5]|       2|
|   2.7|  [6, 7, 8, 9]|       3|
+------+--------------+--------+

Primitive type outputs
```
Diciamo che ho una funzione python square() che fa il quadrato  un numero e voglio registrare questa funzione come Spark UDF.

```
def square(x):
    return x**2
```

Finché l'output della funzione python ha un tipo di dati corrispondente in Spark, posso trasformarlo in UDF. Quando registro UDF, devo specificare il tipo di dati usando i tipi da pyspark.sql.types. Tutti i tipi supportati da PySpark possono essere trovati qui.
Ecco un piccolo trucco: poiché Spark UDF non converte i numeri interi in float, a differenza della funzione Python che funziona sia per gli interi che per i float, uno Spark UDF restituirà una colonna di NULL se il tipo di dati di input non corrisponde al tipo di dati di output, come nell'esempio seguente.
```
# Integer type output
from pyspark.sql.types import IntegerType
square_udf_int = udf(lambda z: square(z), IntegerType())


    
df.select('integers',
           'floats',
           square_udf_int('integers').alias('int_squared'),
           square_udf_int('floats').alias('float_squared'))
.show()

+--------+------+-----------+-------------+
|integers|floats|int_squared|float_squared|
+--------+------+-----------+-------------+
|       1|  -1.0|          1|         null|
|       2|   0.5|          4|         null|
|       3|   2.7|          9|         null|
+--------+------+-----------+-------------+
```
Adesso invece metto il tipo di ritorni Float

```
# float type output
from pyspark.sql.types import FloatType
square_udf_float = udf(lambda z: square(z), FloatType())

df.select('integers',
          'floats',
           square_udf_float('integers').alias('int_squared'),
           square_udf_float('floats').alias('float_squared'))
.show()

+--------+------+-----------+-------------+
|integers|floats|int_squared|float_squared|
+--------+------+-----------+-------------+
|       1|  -1.0|       null|          1.0|
|       2|   0.5|       null|         0.25|
|       3|   2.7|       null|         7.29|
+--------+------+-----------+-------------+
```

Specifying float type output in the Python function

Specificare il tipo di dati nell'output della funzione Python è probabilmente il modo più sicuro. Poiché di solito carico i dati in Spark dalle tabelle Hive i cui schemi sono stati creati da altri, specificando il tipo di dati restituiti significa che l'UDF dovrebbe funzionare come previsto anche se lo schema Hive è cambiato.


```
## Force the output to be float
def square_float(x):
    return float(x**2)

square_udf_float2 = udf(lambda z: square_float(z), FloatType())

df.select('integers',
          'floats',
           square_udf_float2('integers').alias('int_squared'),
          square_udf_float2('floats').alias('float_squared'))
.show()

+--------+------+-----------+-------------+
|integers|floats|int_squared|float_squared|
+--------+------+-----------+-------------+
|       1|  -1.0|        1.0|          1.0|
|       2|   0.5|        4.0|         0.25|
|       3|   2.7|        9.0|         7.29|
+--------+------+-----------+-------------+

```
Composite type outputs

Se l'output della funzione Python è una lista, i valori nell'elenco devono essere dello stesso tipo, specificato in ArrayType() durante la registrazione dell'UDF.

```
from pyspark.sql.types import ArrayType

def square_list(x):
    return [float(val)**2 for val in x]

square_list_udf = udf(lambda y: square_list(y), ArrayType(FloatType()))

df.select('integer_arrays', square_list_udf('integer_arrays')).show()

+--------------+------------------------+
|integer_arrays|<lambda>(integer_arrays)|
+--------------+------------------------+
|        [1, 2]|              [1.0, 4.0]|
|     [3, 4, 5]|       [9.0, 16.0, 25.0]|
|  [6, 7, 8, 9]|    [36.0, 49.0, 64.0...|
+--------------+------------------------+
```
o anche posso fare lo stesso così:
```
def square_array_right(x):
    return np.square(x).tolist()

spark_square_array_right = udf(square_array_right, ArrayType(IntegerType()))

zz = df_np.withColumn('squared', spark_square_array_right('int_arrays'))
zz.show()


+--------------+------------------------+
|integer_arrays|<lambda>(integer_arrays)|
+--------------+------------------------+
|        [1, 2]|              [1.0, 4.0]|
|     [3, 4, 5]|       [9.0, 16.0, 25.0]|
|  [6, 7, 8, 9]|    [36.0, 49.0, 64.0...|
+--------------+------------------------+
```
# Lavorare con Array in Pyspark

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

****Prima Parte****

ESEMPIO 1: voglio sommare ad ogni elemento del Array il valore 1.

ho diversi modi per risolverlo il primo modo è l migliore

**Primo modo**

```
from pyspark.sql.types import ArrayType, StringType, MapType, DoubleType
from pyspark.sql.functions import udf
from pyspark.sql import functions as F
```

e adesso faccio, questo metodo ti fa capire come entrare in ogni singolo elemento dell’array:

```
@udf(ArrayType(DoubleType()))
def sommo_ar(arr):
    dm = []
    for i in range(len(arr)):
        dm.append(arr[i]+1)
    return dm
 
dff = df.withColumn('sommo_uno',sommo_ar(F.col('scores')))
dff.show()
```


Le cose più importanti sono due :
* arr è una lista
* il return deve essere di tipo list

Cosa voglio in output un ArrayType() di tipo essendo scores un arrray di Double voglio che mi restituisca un array di Double visto che sommo 1.
con dm = [] inizializzo un lista vuota.P oi con il ciclo di for ciclo tante volte quanto è grande array ,come vedi ogni array per ciascuna riga a dimensione diversa ,ricordati che la udf lavora riga per riga.

La cosa fondamentale che il tipo del return sia una lista, se non lo è puoi nel caso usare tolist().

Nel mio caso :
 
![image](https://user-images.githubusercontent.com/18244055/231374704-58c65f2c-2196-4c6e-8732-8a95bb3bf590.png)

nella prima riga name=’Joe’ array ha dimensione 3 ,la seconda riga 1,quindi ad ogno riga si inizializza un array vuoto dm[] ,poi si cicla per  la dimesione dll’array.con arr[i]  prendo l’isemo elemento dell’array è ci sommo 1.
Con dm.append (è una appendo ad ogni ciclo il valore iesimo + 1 .

Ecco output:

![image](https://user-images.githubusercontent.com/18244055/231374759-dbcfc523-4cc8-4887-80b4-d24766c0fc9e.png)

 
Posso esempio contare quanti elementi contiene ciascun array:

```
def conta_elementi(listIn):
    count=0
    dimensione_array=len(listIn)
    while (count<dimensione_array):
        count=count+1
    return count

contaUDF = F.udf(conta_elementi,IntegerType())
df= df.withColumn("numCol", contaUDF(F.col('scores')))
df.show()
```

in questo esempio ho usato un ciclo di while ed un output  un solo elemento che è un intero:

![image](https://user-images.githubusercontent.com/18244055/231374993-2b80d5ef-aeb8-4db4-9641-13c4fc8cdde4.png)

**Secondo  modo**

```
@udf(ArrayType(StringType()))
def sommo_ar(arr):
    dm = []
    for i in arr:
           dm.append(i + 1)                      
    return dm
 
dff = df.withColumn('sommo_uno',sommo_ar(F.col('scores')))
dff.show()
```
![image](https://user-images.githubusercontent.com/18244055/231375302-cb0f0a14-e2f3-4451-b982-3336df498a25.png)


La differenza tra il primo ed il secondo metodo è nel for, sel secondo metodo ciclo ogni volta su un elemento dell’array quindi i è un valore dell’array, nel primo ogno volta con arr[i]  entro in ogni singolo elemento dell’array e arr è di tipo list.

Un altro metodo che spesso vedo usare è ,anche se non è molto flessibile per sommare 1 ad ogni elemento

```
@udf(ArrayType(DoubleType()))
def sommo_ar(arr):
    return [x + 1 for x in arr ]

dff = df.withColumn('sommo_array',sommo_ar(F.col('scores')))
dff.show()
```
![image](https://user-images.githubusercontent.com/18244055/231375375-cb2ee2fc-3fd8-4ab0-a186-c203ac0186b7.png)


O anche che un metodo simile a questo:

```
somma_uno_udf = F.udf(lambda  arr: [x + 1 for x in arr], ArrayType(DoubleType()))
dff = df.withColumn('array',somma_uno_udf(F.col('scores')))
dff.show()
```
![image](https://user-images.githubusercontent.com/18244055/231375488-df4604a0-e35e-4067-bf9a-16f659e46d2a.png)

Il primo metodo è il migliore per capire come entrare nell’array.


**Eempio 2 :voglio sommare 1 solo all’elemento dell’array == 2**

Il primo metodo è:

```
@udf(ArrayType(StringType()))
def sommo_ar(arr):
    dm = []
    for i in range(len(arr)):
        if arr[i] == 2.0:
           dm.append(arr[i]+1)
        else:
           dm.append(arr[i])           
    return dm

 dff = df.withColumn('sommo_uno',sommo_ar(F.col('scores')))
dff.show()
```
![image](https://user-images.githubusercontent.com/18244055/231375675-8ca2b85b-4cdb-4f68-916c-9926b26fd801.png)

Usando il secondo metodo:

```
@udf(ArrayType(StringType()))
def sommo_ar(arr):
    dm = []
    for i in arr:
        if i == 2.0:
           dm.append(i + 1)
        else:
           dm.append(i)  
           
    return dm
 
dff = df.withColumn('sommo_uno',sommo_ar(F.col('scores')))
dff.show()
```
 
![image](https://user-images.githubusercontent.com/18244055/231375944-15478c2e-74c0-4fd9-9f01-6f7263b8e270.png)

Utilizza il primo metodo ti permette di fare molte cose in più dopo vediamo degli esempi.


Come detto potevo voler che mi restituisse un Array di Stringhe ,basta fare:

```
@udf(ArrayType(StringType()))
def sommo_ar(arr):
    dm = []
    for i in range(len(arr)):
        dm.append(str(arr[i]))
    return dm
 
dff = df.withColumn('sommo_uno',sommo_ar(F.col('scores')))
dff.show()
```

ho inserito str per convertire ogni elemento in stringa

 
![image](https://user-images.githubusercontent.com/18244055/231376039-16b5e9bc-be5c-4cf4-87c2-2ddc07dc4b5a.png)


come vedi il tipo di sommo_uno è un array di stringhe.

**Esempio 3 :aggiungere valori all’array**

Essendo arr un lista  posso usare tutte le funzioni sulle liste ,esempio aggiungere elementi :

```
@udf(ArrayType(StringType()))
def sommo_ar(arr):
    arr.extend([4, 5])
        
    return arr
 
dff = df.withColumn('sommo_uno',sommo_ar(F.col('scores')))
```

![image](https://user-images.githubusercontent.com/18244055/231376337-58e58d6e-534b-4c75-ab05-7d0d9ab602aa.png)

come vedi ad ogni riga in ogni array ho aggiunto 4.0 e 5.0.

Concentriamoli solo sul primo metodo .esempio voglio eliminare un valore dall’array se esempio == 2

```
@udf(ArrayType(StringType()))
def sommo_ar(arr):
    dm = []
    for i in range(len(arr)):
        if arr[i] != 2.0:
           dm.append(arr[i])
    return dm
 
dff = df.withColumn('elimino_valore',sommo_ar(F.col('scores')))
dff.show()
```
![image](https://user-images.githubusercontent.com/18244055/231376437-18ca489a-cf34-4ee7-a3c9-bc575b3932ec.png)


**Esempio 4 :voglio somma gli elementi man mano che scorrono:**
posso fare la somma tra gli elementi
```
@udf(ArrayType(DoubleType()))
def sommo_elementi_arr(arr):
    dm = []
    for i in range(0,len(arr)-1):
        dm.append(arr[i] + arr[i+1])
    return dm
 
dff = df.withColumn('sommo_array',sommo_elementi_arr(F.col('scores')))
dff.show()
```
![image](https://user-images.githubusercontent.com/18244055/231377363-5901c828-39d5-4ad4-a25c-9ad745deab1c.png)

come vedi nel caso di un solo elemento dell’array mi da null ,devo mettere una condizione se l’array ha dimensione 1 non fare somma:

```
@udf(ArrayType(DoubleType()))
def sommo_elementi_arr2(arr):
    dm = []
    if len(arr) ==1 :
        dm.append(arr[0])
    else:
        for i in range(0,len(arr)-1):
            dm.append(arr[i] + arr[i+1])
    return dm
 
dff = df.withColumn('sommo_array_2',sommo_elementi_arr2(F.col('scores')))
dff.show()
```
![image](https://user-images.githubusercontent.com/18244055/231377509-c83bce9d-00eb-4a8e-b887-de0794c25fbe.png)

come vedi in questo caso l’output ha dimensioni diversi dell’array di input 

****Esempio 5: Ordinare la lista contenuta:

```
def conta_elementi(listIn):
    total =[]
    for i in range(len(listIn)):
        total.append(listIn[i])
    total.sort()
    return total

contaUDF = F.udf(conta_elementi,ArrayType(DoubleType()))
df= df.withColumn("order_array", contaUDF(F.col('scores')))
df.show()
```
![image](https://user-images.githubusercontent.com/18244055/231377712-eaac2e74-71a5-4326-b71e-dd2a05452d4d.png)

essendo total una lista posso usare funzioni tipiche delle liste di python ,in questo caso ho usato sort()

Attendo non mettere la funzione python nel return :

```
def conta_elementi(listIn):
    total =[]
    for i in range(len(listIn)):
        total.append(listIn[i])
    total
    return total.sort()

contaUDF = F.udf(conta_elementi,ArrayType(DoubleType()))
df= df.withColumn("order_array", contaUDF(F.col('scores')))
df.show()
```

![image](https://user-images.githubusercontent.com/18244055/231377802-1caaa037-1742-4a20-9aee-987131949364.png)
 
ti restituisce null

**Seconda Parte: Return singolo valore**

Voglio contare gli elementi dell’array, questo esempio lo avevo visto prima:

```
def conta_elementi(listIn):
    count=0
    dimensione_array=len(listIn)
    while (count<dimensione_array):
        count=count+1
    return count

contaUDF = F.udf(conta_elementi,IntegerType())
df= df.withColumn("numCol", contaUDF(F.col('scores')))
df.show()
```
![image](https://user-images.githubusercontent.com/18244055/231378634-4f461e7d-2041-4e64-9038-63f8b7201bf8.png)

in questo esempio ho usato un ciclo di while ed un output  un solo elemento che è un intero:

se adesso voglio sommare gli elementi dell’array che poi è un tipo lista.

```
def conta_elementi(listIn):
    total=0.0
    n=0
    while (n<len(listIn)):
        total=total+listIn[n]
        n= n +1
    return total

contaUDF = F.udf(conta_elementi,DoubleType())
df= df.withColumn("sum_array", contaUDF(F.col('scores')))
df.show()
```
![image](https://user-images.githubusercontent.com/18244055/231380602-e94dd9d4-ce4d-48de-a4c5-199d811f81a1.png)

Attento al tipo di ritorno se nello stesso esempio avessi messo IntegerType:

```
def conta_elementi(listIn):
    total=0.0
    n=0
    while (n<len(listIn)):
        total=total+listIn[n]
        n= n +1
    return total

contaUDF = F.udf(conta_elementi,IntegerType())
df= df.withColumn("sum_array", contaUDF(F.col('scores')))
df.show()
```
come  vedi ti da null come ritorno

![image](https://user-images.githubusercontent.com/18244055/231380670-1ad71067-36bd-442c-aa61-178b4fe80e04.png)


stai attento al tipo di ritorno.

**Calcolo della media :**

non esiste una funzione tipo mean() per la lista ,almeno non l’ho trovata ,ma posso fare così:

```
def conta_elementi(listIn):
    import statistics
    total =[]
    for i in range(len(listIn)):
        total.append(listIn[i])
    ll = statistics.mean(total)
    return ll

contaUDF = F.udf(conta_elementi,DoubleType())
df= df.withColumn("media_array", contaUDF(F.col('scores')))
df.show()
```

![image](https://user-images.githubusercontent.com/18244055/231383032-5bfd523f-17e4-487e-85dd-5400f2dd4a4a.png)
 

come vedi in questo esempio ,si è fatto un passo in avanti ,mi sono importato una libreria esterna ed applicata alla lista total.

**Terza parte.**

Questa è la parte più usata soprattutto su elaborazioni complesse e utilizzo di algoritmi, esempio il calcolo delle medie mobili o altro.

Vedremo come fatto prima:

* Trasformazione in pd.Series:
* Trasformazione in np.Array:

Trasformazione in pd.Series:

```
def conta_elementi(listIn):

    x = pd.Series(listIn)
    x = x.tolist()
    return x

contaUDF = F.udf(conta_elementi,ArrayType(DoubleType()))
df= df.withColumn("array_da_pandas", contaUDF(F.col('scores')))
df.show()
```

come vedi l’output è 

![image](https://user-images.githubusercontent.com/18244055/231383790-c039610e-3038-4af7-b2ba-3932685a24b6.png)

la cosa importante e che trasformo array di input in una series Pandas e poi restituisco come lista.In questo caso mettere il tolist() nel return funziona:

```
def conta_elementi(listIn):

    x = pd.Series(listIn)
    return x.tolist()

contaUDF = F.udf(conta_elementi,ArrayType(DoubleType()))
df= df.withColumn("array_da_pandas", contaUDF(F.col('scores')))
df.show()
```
![image](https://user-images.githubusercontent.com/18244055/231384823-97c256ea-5685-4dcf-a723-2503aa632c2b.png)

la cosa fondamentale e che adesso posso fare quello che voglio.

**Trasformazione in np.Array**

```
def conta_elementi(listIn):

    x = np.array(listIn)
    return x.tolist()

contaUDF = F.udf(conta_elementi,ArrayType(DoubleType()))
df= df.withColumn("array_da_numpy", contaUDF(F.col('scores')))
df.show()
```
![image](https://user-images.githubusercontent.com/18244055/231385105-1bec6f11-d476-4cf5-803d-0b6e25ed52fc.png)

Anche in questo caso importante è tolist().

Posso usare delle funzioni delle series Pandas per calcolare esempio il valore massimo dell’array:

```
@udf(DoubleType())
def valore_massimo(arr):
    series = pd.Series(arr)   
    ewm = series.max()  
    return float(ewm)

df = df.withColumn('massimo', valore_massimo(F.col('scores')))
```
![image](https://user-images.githubusercontent.com/18244055/231385187-a36f98d2-102f-4a8d-b557-479fe52b4ba9.png)

o anche la media:

```
@udf(DoubleType())
def media(arr):  
    series = pd.Series(arr)   
    ewm = series.mean()
    return float(ewm)

df = df.withColumn('media', media(F.col('scores')))
```
![image](https://user-images.githubusercontent.com/18244055/231388508-dd5243db-69de-4c85-a18a-a88205ef397a.png)

anche la media mobile:

```
@udf(DoubleType())
def arr_to_ewm(arr):
    series = pd.Series(arr)
    ewm = series.ewm(alpha=0.5).mean().iloc[-1]
    return float(ewm)

df = df.withColumn('price_ema_30mins', arr_to_ewm(F.col('scores')))
```

![image](https://user-images.githubusercontent.com/18244055/231388821-65e9c01f-4a6f-4615-9df5-308ccff6c408.png)

**Quarta Parte :Array di Array**

Una cosa che ho utilizzata per il trend è quello di avere come output un Array[Array()],guarda però anche esempio 2

Esempio 1

```
def holt_fit(y,x):
    Y = np.array(y)
    x = np.array(x)
    X = [x for x in range(0, x.shape[0] + 11)]
    sesaon = int(Y.shape[0] / 2)
    triple_model = ExponentialSmoothing(Y, seasonal_periods=sesaon, trend='add', seasonal='add').fit()
    predictions = triple_model.forecast(10)
    predictions_list = np.around(predictions, decimals=1).tolist()
    list_int = [float(s) for s in X]
    y_int = [float(s) for s in Y]
    predictions_int = [float(s) for s in predictions_list]
    return [list_int] + [y_int + predictions_int]

udf_holt_fit = F.udf(holt_fit, ArrayType(ArrayType(FloatType())))

trendsFit = trans.withColumn('holt_winters', udf_holt_fit(trans.y, trans.x))
trendsFit.select('holt_winters').show()

trendsFit = trendsFit.withColumn('y', F.col('holt_winters').getItem(1)) \
                     .withColumn('x', F.col('holt_winters').getItem(0))
trendsFit.show()
```

il return:

return [list_int] + [y_int + predictions_int]

* list_int è un Array mettendo le parentesi [] 

* y_int + predictions_int è una Array 

mettendo la + creo un [],[]

nell’udf come ritorno devo mettore ArrayType(ArrayType(FloatType())):
```
udf_holt_fit = F.udf(holt_fit, ArrayType(ArrayType(FloatType())))
```
ecco l’output:

![image](https://user-images.githubusercontent.com/18244055/231389131-588c9535-60f2-469c-81f7-b27b27475b86.png)

nel caso dopo voglio dividere le due parti:

```
trendsFit = trendsFit.withColumn('y', F.col('holt_winters').getItem(1)) \
                     .withColumn('x', F.col('holt_winters').getItem(0))
trendsFit.show()
```
![image](https://user-images.githubusercontent.com/18244055/231389303-d4e6f244-8ac0-454f-ba33-486ebc0b850e.png)

**Esempio 2**

A differenza da quello che è stato fatto nell’esempio 1 ,per la parte di trend Prometeia , anche se per me output è un Array di Array ,hanno dato come output un Array :

```
def lin_fit(x, y):
    lm = LinearRegression(n_jobs=-1)
    lm = lm.fit(np.array(x).reshape(np.array(x).shape[0], 1), np.array(y))
    return [float(lm.intercept_)] + [float(coeff) for coeff in lm.coef_]

udf_lin_fit = udf(lin_fit, ArrayType(FloatType()))

trendsFit = df.withColumn('lin_fit_params', udf_lin_fit(df.norm_x, df.norm_y)) 
```

come vedi il return doveva essere Array di Array ma ha funzionato.Secondo me devi provare ed occhio al tipo di ritorno sempre.

Altra udf 

Metto ad una colonna 

```
mese_ita = F.udf(mese_ita, StringType())

ss = account.select('snapshot_date').distinct()
w = Window.orderBy(F.desc("snapshot_date"))
result = ss.withColumn("index", F.row_number().over(w))\
           .withColumn('ss', F.udf(lambda x: "month_" + str(x))(F.col('index')))\
           .withColumn('tt', F.udf(lambda x: "label_month_" + str(x))(F.col('index')))
account = account.join(result, on=['snapshot_date'])
```



