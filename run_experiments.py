import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from sklearn.metrics import confusion_matrix

# Import from main script
from pubmed_classification import create_spark_session, load_data, build_pipeline, DATA_DIR

def run_experiments():
    spark = create_spark_session()
    
    # Ensure plots directory exists
    if not os.path.exists("plots"):
        os.makedirs("plots")

    # Load Data
    train_path = os.path.join(DATA_DIR, "train.txt")
    test_path = os.path.join(DATA_DIR, "test.txt")
    
    print("Loading data...")
    train_df = load_data(spark, train_path)
    test_df = load_data(spark, test_path)
    
    # Sample training data for faster experimentation (e.g., 5%)
    print("Sampling training data (5%)...")
    train_sample = train_df.sample(withReplacement=False, fraction=0.05, seed=42)
    train_sample.cache() # Cache for multiple runs
    
    print(f"Training sample size: {train_sample.count()}")
    
    results = []

    # --- Experiment 1: Logistic Regression Regularization ---
    reg_params = [0.01, 0.1, 0.5]
    for reg in reg_params:
        print(f"Running LR with regParam={reg}...")
        stages = build_pipeline()
        lr = LogisticRegression(maxIter=10, regParam=reg, family="multinomial")
        stages.append(lr)
        pipeline = Pipeline(stages=stages)
        
        model = pipeline.fit(train_sample)
        predictions = model.transform(test_df)
        
        evaluator = MulticlassClassificationEvaluator(metricName="f1")
        f1 = evaluator.evaluate(predictions)
        
        results.append({
            "Model": "Logistic Regression",
            "Parameter": f"regParam={reg}",
            "F1 Score": f1
        })
        print(f"F1: {f1}")

    # --- Experiment 2: Random Forest Trees ---
    num_trees = [10, 30]
    for trees in num_trees:
        print(f"Running RF with numTrees={trees}...")
        stages = build_pipeline()
        rf = RandomForestClassifier(numTrees=trees, maxDepth=5, seed=42)
        stages.append(rf)
        pipeline = Pipeline(stages=stages)
        
        model = pipeline.fit(train_sample)
        predictions = model.transform(test_df)
        
        evaluator = MulticlassClassificationEvaluator(metricName="f1")
        f1 = evaluator.evaluate(predictions)
        
        results.append({
            "Model": "Random Forest",
            "Parameter": f"trees={trees}",
            "F1 Score": f1
        })
        print(f"F1: {f1}")

    # --- Visualization ---
    print("Generating plots...")
    df_results = pd.DataFrame(results)
    
    # 1. Bar Plot
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_results, x="Parameter", y="F1 Score", hue="Model", palette="viridis")
    plt.title("Model Performance Comparison (F1 Score)")
    plt.ylim(0, 1.0)
    plt.ylabel("F1 Score")
    plt.xlabel("Hyperparameters")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("plots/experiment_results.png")
    print("Plot saved to plots/experiment_results.png")

    # 2. Confusion Matrix for Best Model (LR reg=0.1)
    print("Generating Confusion Matrix for best model...")
    # Re-train best model to get predictions
    stages = build_pipeline()
    lr = LogisticRegression(maxIter=10, regParam=0.1, family="multinomial")
    stages.append(lr)
    pipeline = Pipeline(stages=stages)
    model = pipeline.fit(train_sample)
    predictions = model.transform(test_df)
    
    # Extract predictions and labels
    preds_and_labels = predictions.select("prediction", "label").collect()
    y_pred = [row.prediction for row in preds_and_labels]
    y_true = [row.label for row in preds_and_labels]
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['BG', 'OBJ', 'METH', 'RES', 'CONC'],
                yticklabels=['BG', 'OBJ', 'METH', 'RES', 'CONC'])
    plt.title('Confusion Matrix (Logistic Regression)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig("plots/confusion_matrix.png")
    print("Plot saved to plots/confusion_matrix.png")
    
    # Save raw results
    df_results.to_csv("plots/results.csv", index=False)
    
    spark.stop()

if __name__ == "__main__":
    run_experiments()
