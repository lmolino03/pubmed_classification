import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pyspark.sql.functions import length, col

# Import from main script
from pubmed_classification import create_spark_session, load_data, DATA_DIR, LABEL_MAPPING

def run_eda():
    spark = create_spark_session()
    
    # Ensure plots directory exists
    if not os.path.exists("plots"):
        os.makedirs("plots")

    # Load Data (Train set is sufficient for EDA)
    train_path = os.path.join(DATA_DIR, "train.txt")
    print("Loading training data for EDA...")
    df = load_data(spark, train_path)
    
    # Cache for performance
    df.cache()
    
    print(f"Total records: {df.count()}")

    # --- 1. Label Distribution ---
    print("Analyzing label distribution...")
    label_counts = df.groupBy("label").count().toPandas()
    
    # Map numeric labels back to names for plotting
    inv_map = {v: k for k, v in LABEL_MAPPING.items()}
    label_counts['Label Name'] = label_counts['label'].map(inv_map)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=label_counts, x='Label Name', y='count', palette='viridis')
    plt.title('Distribution of Classes in Training Set')
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("plots/eda_label_distribution.png")
    print("Saved plots/eda_label_distribution.png")

    # --- 2. Sentence Length Distribution ---
    print("Analyzing sentence length distribution...")
    # Calculate length in characters
    df_len = df.withColumn("length", length(col("text")))
    
    # Sample for plotting (plotting millions of points is slow/unnecessary)
    # Taking a 10% sample
    pdf_len = df_len.select("length", "label").sample(fraction=0.1, seed=42).toPandas()
    pdf_len['Label Name'] = pdf_len['label'].map(inv_map)
    
    plt.figure(figsize=(12, 6))
    sns.histplot(data=pdf_len, x='length', hue='Label Name', kde=True, bins=50, palette='viridis')
    plt.title('Sentence Length Distribution by Class (Sampled)')
    plt.xlabel('Length (characters)')
    plt.ylabel('Count')
    plt.xlim(0, 500) # Limit x-axis to focus on main distribution
    plt.tight_layout()
    plt.savefig("plots/eda_sentence_length.png")
    print("Saved plots/eda_sentence_length.png")
    
    # Boxplot for length
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=pdf_len, x='Label Name', y='length', palette='viridis')
    plt.title('Sentence Length Boxplot by Class')
    plt.ylim(0, 500)
    plt.tight_layout()
    plt.savefig("plots/eda_length_boxplot.png")
    print("Saved plots/eda_length_boxplot.png")

    spark.stop()

if __name__ == "__main__":
    run_eda()
