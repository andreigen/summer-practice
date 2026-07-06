# Исходные данные

Файл `Youtube_Data.csv` в этой папке имеет требуемые 376 строк и 15 столбцов и создан как демонстрационный синтетический набор, потому что оригинальный Kaggle CSV не был приложен к заданию.

Для финальной сдачи замените его на настоящий файл с Kaggle:
https://www.kaggle.com/datasets/imaadmahmood/youtube-video-statistics-and-metadata/versions/2

Остальной проект не требует изменений: после замены выполните:

```bash
python src/etl_pipeline.py --mock
python src/train_model.py
```

Для реального второго источника задайте `YOUTUBE_API_KEY` и запустите ETL без `--mock`.
