# Pandas UDF
Hai quattro modalità per utilizzo di Pandas UDF:

**1. Scalar Pandas UDF**

* Trasforma Pandas Series in Pandas Series e restituisce una colonna Spark
* La stessa lunghezza dell'input e dell'output
* Dalla versione Pyspark 3.0 Trasforma un iteratore di serie Pandas in un iteratore di serie Pandas e restituisce una colonna Spark.

Old Style Pyspark 2+
```
from pyspark.sql.functions import pandas_udf, PandasUDFType
@pandas_udf("long", PandasUDFType.SCALAR)
def pandas_plus_one(v):
  # `v` is a pandas Series
  return v + 1 # outputs a pandas Series
df.select(pandas_plus_one("id").alias("id")).show()
```

**New Style Pyspark 3 +**

```
import pandas as pd
from pyspark.sql.functions import pandas_udf
@pandas_udf('long')
def pandas_plus_one(s: pd.Series) -> pd.Series:
  # `s` is a pandas Series
  return s + 1 # outputs a pandas Series


df.select(pandas_plus_one("id")).show()
```

Importante crea una nuova colonna e long è il tipo di ritorno della nuova colonna
Come vedi in questo caso andando su una solo colonna del DataFrames Spark nella Pandas Udf la colonna è un tipo Series.

```
@pandas_udf("long", PandasUDFType.SCALAR_ITER)
def pandas_plus_one(vv):
    # `vv` is an iterator of pandas Series.
    # outputs an iterator of pandas Series.
return map(lambda v: v + 1, vv)

df.select(pandas_plus_one("id").alias("id")).show()
```

**2.Scalar Iterator Pandas UDF**

* Trasforma un iteratore di serie Pandas in un iteratore di serie Pandas e restituisce una colonna Spark.

Old Style Pyspark 2+
```
@pandas_udf("long", PandasUDFType.SCALAR_ITER)
def pandas_plus_one(vv):
    # `vv` is an iterator of pandas Series.
    # outputs an iterator of pandas Series.
return map(lambda v: v + 1, vv)

spark.range(3).select(pandas_plus_one("id").alias("id")).show()
```
Posso passare anche due colonne
```
from pyspark.sql.functions import pandas_udf, PandasUDFType
@pandas_udf('long', PandasUDFType.SCALAR_ITER)
def multiply_two(iterator):
    return (a * b for a, b in iterator)

df.select(multiply_two("id", "id")).show()
```

New Style Pyspark 3 +
```
@pandas_udf("long")
def pandas_plus_one(vv: Iterator[pd.Series]) -> Iterator[pd.Series]:
  return map(lambda v: v + 1, vv)
  
df.select(pandas_plus_one("id").alias("id")).show()
```
Posso anche passare due colonne:
```
@pandas_udf("long")
def multiply_two(iterator: Iterator[Tuple[pd.Series, pd.Series]]) -> Iterator[pd.Series]:
  return (a * b for a, b in iterator)
  
df.select(multiply_two("id", "id")).show()
```

**3.Series to Scalar**

* Suddivide ogni gruppo come serie Pandas, applica una funzione a ciascuno di essi e lo combina come colonna Spark ▪ La funzione prende una serie Pandas e restituisce un singolo valore scalare aggregato

Old Style Pyspark 2+
```
df = spark.createDataFrame(
[(1, 1.0), (1, 2.0), (2, 3.0), (2, 5.0), (2, 10.0)], ("id", "v"))
df.show()

@pandas_udf("double", PandasUDFType.GROUPED_AGG)
def pandas_mean(v):
    return v.sum()

df.select(pandas_mean(df['v'])).show()

+---+----+
| id|   v|
+---+----+
|  1| 1.0|
|  1| 2.0|
|  2| 3.0|
|  2| 5.0|
|  2|10.0|
+---+----+

+--------------+
|pandas_mean(v)|
+--------------+
|          21.0|
+--------------+
```

New Style Pyspark 3 +
```
import pandas as pd
from pyspark.sql.functions import pandas_udf

@pandas_udf("double")
def pandas_mean(v: pd.Series) -> float:
    return v.sum()

df.select(pandas_mean(df['v'])).show()


+---+----+
| id|   v|
+---+----+
|  1| 1.0|
|  1| 2.0|
|  2| 3.0|
|  2| 5.0|
|  2|10.0|
+---+----+

+--------------+
|pandas_mean(v)|
+--------------+
|          21.0|
+--------------+
```


**4.Grouped Map Pandas UDF** 

* Suddivide ogni gruppo in un Pandas DataFrame, applica una funzione a ciascuno di essi e lo combina in uno Spark DataFrame 
* La funzione prende un Pandas DataFrame e restituisce un Pandas DataFrame 

Old Style Pyspark 2+
```
import pandas as pd
from pyspark.sql.functions import pandas_udf, PandasUDFType
df = spark.createDataFrame(
[(1, 1.0), (1, 2.0), (2, 3.0), (2, 5.0), (2, 10.0)], ("id", "v"))

@pandas_udf(df.schema, PandasUDFType.GROUPED_MAP)
def subtract_mean(pdf):
    v = pdf.v
    return pdf.assign(v=v - v.mean())

df.groupby("id").apply(subtract_mean).show()


+---+----+
| id|   v|
+---+----+
|  1|-0.5|
|  1| 0.5|
|  2|-3.0|
|  2|-1.0|
|  2| 4.0|
+---+----+
Importante df.schema è il tipo di ritorno 

```
New Style Pyspark 3 +

```
def subtract_mean(pdf: pd.DataFrame) -> pd.DataFrame:
    v = pdf.v
    return pdf.assign(v=v - v.mean())

df.groupby(“id").applyInPandas(subtract_mean, df.schema).show()
```

come metti il tipo e lecolonne di ritorno in df.schema

puoi anche fare  :
```
df.groupby("id").applyInPandas(subtract_mean, "id int, v  int").show()
```

Posso anche crearmi un uscita una colonna in più
```
    def subtract_mean(pdf: pd.DataFrame) -> pd.DataFrame:
        v = pdf.v
        aa = v - v.mean()
        pdf["aa"] = aa
        return pdf

    df.groupby("id").applyInPandas(subtract_mean, "id int, v  int, aa int").show()
    return None

# come vedi ho definito il output anche il tipo della variabile in più aa int

+---+---+---+
| id|  v| aa|
+---+---+---+
|  1|  1|  0|
|  1|  2|  0|
|  2|  3| -3|
|  2|  5| -1|
|  2| 10|  4|
+---+---+---+
```
