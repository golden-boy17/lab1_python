# Описание витрины признаков (`data/processed/features.parquet`)

| Колонка | Тип | Источник | Как получена | Модель |
|---|---|---|---|---|
| id | int64 | ключ | идентификатор записи из clean.parquet | нет |
| hour | int16 | цель (регрессия) | час из столбца date (0–23) | нет |
| primary_type | string | цель / группа | тип преступления из clean.parquet | нет |
| arrest | int8 | цель (классификация) | флаг ареста (0/1) | нет |
| year | int16 | дата | год совершения преступления | да |
| month | int8 | дата | месяц (1–12) | да |
| day | int8 | дата | день месяца (1–31) | да |
| dayofweek | int8 | дата | день недели (0–6) | да |
| is_weekend | int8 | дата | флаг выходного (dayofweek >= 5) | да |
| days_since_start | int32 | дата | дней с минимальной даты набора | да |
| beat | float32 | исходные числовые | код полицейского участка | да |
| district | float32 | исходные числовые | номер района полиции | да |
| ward | float32 | исходные числовые | номер избирательного округа | да |
| community_area | float32 | исходные числовые | номер района города | да |
| domestic | int8 | исходные числовые | флаг бытового преступления (0/1) | да |
| primary_type_freq | float32 | категория | доля записей с данным primary_type | да |
| description_freq | float32 | категория | доля записей с данным description | да |
| location_description_freq | float32 | категория | доля записей с данным location_description | да |
| iucr_freq | float32 | категория | доля записей с данным кодом iucr | да |
| district_count | int32 | агрегат по группе | число записей в районе district | да |
| district_beat_median | float32 | агрегат по группе | медиана beat внутри district | да |
| beat_diff_from_dist_med | float32 | агрегат по группе | отклонение beat от медианы района | да |
| text_len | int32 | текст | длина description в символах | да |
| word_count | int16 | текст | число слов в description | да |
| entity_num_count | int8 | текст | число сумм/единиц измерения (регулярное выражение) | да |
| entity_code_count | int8 | текст | число кодов вида буква+цифры | да |
| has_over | int8 | текст | наличие слова `over` | да |
| has_under | int8 | текст | наличие слова `under` | да |
| has_simple | int8 | текст | наличие слова `simple` | да |
| has_aggravated | int8 | текст | наличие слова `aggravated` | да |
| has_poss | int8 | текст | наличие слова `poss` | да |
| has_retail | int8 | текст | наличие слова `retail` | да |
