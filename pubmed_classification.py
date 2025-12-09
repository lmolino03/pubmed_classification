

from pyspark.sql import SparkSession
from pyspark.sql.functions import udf, col, trim, length
from pyspark.sql.types import StructType, StructField, StringType, DoubleType
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, HashingTF, IDF, StringIndexer
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.mllib.evaluation import MulticlassMetrics
import os
import sys

# --- Configuration ---
APP_NAME = "PubMed 200k RCT Classifier"
MEMORY = "8g"
DATA_DIR = "pubmed-rct/PubMed_200k_RCT"
MODELS_DIR = "models"

# Label Mapping
LABEL_MAPPING = {
    'BACKGROUND': 0.0,
    'OBJECTIVE': 1.0,
    'METHODS': 2.0,
    'RESULTS': 3.0,
    'CONCLUSIONS': 4.0
}

def create_spark_session():
    """Initializes SparkSession with configured memory."""
    print(f"Initializing SparkSession with {MEMORY} driver memory...")
    spark = SparkSession.builder \
        .appName(APP_NAME) \
        .config("spark.driver.memory", MEMORY) \
        .config("spark.sql.shuffle.partitions", "200") \
        .getOrCreate()
    return spark

def parse_line(line):
    """Parses a single line from the dataset."""
    line = line.strip()
    # Skip abstract IDs (start with ###) or empty lines
    if not line or line.startswith("###"):
        return None
    
    parts = line.split("\t")
    if len(parts) < 2:
        return None
    
    label_str = parts[0]
    text = parts[1]
    
    label = LABEL_MAPPING.get(label_str)
    if label is None:
        return None
        
    return (label, text)

def load_data(spark, file_path):
    """Loads text file and converts to DataFrame."""
    print(f"Loading data from {file_path}...")
    
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} not found.")
        sys.exit(1)

    # Read as RDD to handle custom parsing logic efficiently
    rdd = spark.sparkContext.textFile(file_path)
    
    # Parse and filter
    parsed_rdd = rdd.map(parse_line).filter(lambda x: x is not None)
    
    # Define Schema
    schema = StructType([
        StructField("label", DoubleType(), False),
        StructField("text", StringType(), False)
    ])
    
    # Create DataFrame
    df = spark.createDataFrame(parsed_rdd, schema)
    return df

def build_pipeline():
    """Builds the ML pipeline."""
    print("Building ML Pipeline...")
    
    # 1. Tokenization
    tokenizer = RegexTokenizer(inputCol="text", outputCol="words", pattern="\\W")
    
    # 2. StopWords Removal
    remover = StopWordsRemover(inputCol="words", outputCol="filtered")
    
    # 3. TF-IDF
    hashingTF = HashingTF(inputCol="filtered", outputCol="rawFeatures", numFeatures=2**16)
    idf = IDF(inputCol="rawFeatures", outputCol="features")
    
    # Pipeline stages (excluding model for now)
    return [tokenizer, remover, hashingTF, idf]

def train_and_evaluate(spark, train_df, test_df, model_type="lr"):
    """Trains a model and evaluates it."""
    print(f"\n--- Training {model_type.upper()} Model ---")
    
    stages = build_pipeline()
    
    if model_type == "lr":
        # Logistic Regression
        ml_model = LogisticRegression(maxIter=10, regParam=0.01, elasticNetParam=0.0, family="multinomial")
    elif model_type == "rf":
        # Random Forest
        # Note: RF can be slow with high dimensionality (hashingTF), limiting depth and trees for demo
        ml_model = RandomForestClassifier(numTrees=20, maxDepth=5, seed=42)
    else:
        raise ValueError("Unknown model type")
    
    stages.append(ml_model)
    pipeline = Pipeline(stages=stages)
    
    # Train
    print("Fitting model...")
    model = pipeline.fit(train_df)
    
    # Make predictions
    print("Evaluating on Test set...")
    predictions = model.transform(test_df)
    
    # Evaluate
    evaluator_acc = MulticlassClassificationEvaluator(metricName="accuracy")
    evaluator_f1 = MulticlassClassificationEvaluator(metricName="f1")
    evaluator_prec = MulticlassClassificationEvaluator(metricName="weightedPrecision")
    evaluator_rec = MulticlassClassificationEvaluator(metricName="weightedRecall")
    
    acc = evaluator_acc.evaluate(predictions)
    f1 = evaluator_f1.evaluate(predictions)
    prec = evaluator_prec.evaluate(predictions)
    rec = evaluator_rec.evaluate(predictions)
    
    print(f"Results for {model_type.upper()}:")
    print(f"Accuracy:  {acc:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    
    # Confusion Matrix
    print("Confusion Matrix:")
    # We can use the RDD-based MulticlassMetrics for a nice confusion matrix, 
    # but it requires (prediction, label) tuples of floats.
    predictionAndLabels = predictions.select("prediction", "label").rdd.map(lambda row: (float(row.prediction), float(row.label)))
    metrics = MulticlassMetrics(predictionAndLabels)
    print(metrics.confusionMatrix().toArray())
    
    # Save model
    model_path = os.path.join(MODELS_DIR, f"model_{model_type}")
    print(f"Saving model to {model_path}...")
    model.write().overwrite().save(model_path)
    
    return model
