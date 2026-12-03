# Sistema Inteligente Híbrido de Triaje Clínico

Proyecto integrador de cierre de asignatura que integra razonamiento simbólico (JSON), aprendizaje supervisado, no supervisado, por refuerzo y profundo sobre una plataforma de apoyo al triaje hospitalario.

## Estructura del Repositorio
- `reglas_experto.json`: Base de conocimiento con 10 reglas clínicas IF-THEN y niveles de confianza [0.0, 1.0].
- `motor_reglas.py`: Motor de inferencia seguro sin `eval()`.
- `fusion_hibrida.py`: Módulo de integración entre probabilidades de ML y confianza simbólica.
- `01_modulo1_reglas_json.ipynb`: Creación, validación y pruebas unitarias del Módulo 1.
- `02_modulo2_supervisado.ipynb`: Entrenamiento de KNN, SVM y MLP, matrices de confusión y fusión híbrida.
- `03_modulo3_nosup_qlearning.ipynb`: K-Means (método del codo), SOM (MiniSom) y agente Q-Learning (MDP).
- `04_modulo4_cnn_integracion.ipynb`: Entrenamiento de CNN (MobileNetV2) sobre radiografías y demo multimodal en vivo.
- `data/dataset_clinico.csv`: Dataset tabular clínico con las 7 variables requeridas.
- `outputs/`: Gráficas y tablas de métricas generadas por cada módulo.
- `requirements.txt`: Dependencias de Python.

## Instrucciones de Ejecución (Google Colab + Drive)
1. Subir la carpeta del proyecto a `Google Drive / Mi unidad / Proyecto_Triaje_IA/`.
2. Colocar el dataset de radiografías (Chest X-Ray: carpetas `NORMAL` y `PNEUMONIA`) en `data/imagenes_medicas/train/` y `data/imagenes_medicas/val/`.
3. Ejecutar los notebooks en orden secuencial del `01` al `04` (activar GPU T4 en el notebook `04`).
4. Para la demostración en vivo de los 3 pacientes, ejecutar únicamente la Celda 1 y la Celda 3 del notebook `04_modulo4_cnn_integracion.ipynb`.
