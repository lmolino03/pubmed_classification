# PubMed 200k RCT Text Classification

Este proyecto implementa un sistema de clasificación de textos médicos utilizando **Apache Spark MLlib**. El objetivo es categorizar oraciones de abstracts en 5 clases: *BACKGROUND, OBJECTIVE, METHODS, RESULTS, CONCLUSIONS*.

## Requisitos
- Python 3.12.9
- Apache Spark 4.0.1(PySpark)
- Dependencias adicionales: `pandas`, `matplotlib`, `seaborn`, `py7zr`

## Estructura del Proyecto
- **`pubmed_classification.py`**: Script principal con el pipeline de Spark (ETL, Preprocesamiento, Entrenamiento).
- **`run_experiments.py`**: Script para ejecutar experimentos, ajustar hiperparámetros y generar gráficas.
- **`plots/`**: Directorio con las gráficas generadas.

## Uso
1. **Preparar Datos**: Asegúrate de que `train.7z` esté en `pubmed-rct/PubMed_200k_RCT`.
2. **Ejecutar Experimentos**:
   ```bash
   python run_experiments.py
   ```

## Resultados
El modelo de **Regresión Logística** obtuvo un **F1-Score de 0.73**, superando a Random Forest en este dataset.
