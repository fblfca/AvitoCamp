"""Подготовить полный CSV прогнозов для упаковки в формат Stepik."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker


data_dir = Path('data')
model_path = Path('notebooks/upgraded_model.cbm')
output_path = Path('submission.csv')

categorical_columns = ['category', 'location_id']
numeric_columns = [
    'pctr', 'price', 'item_age_days', 'user_known', 'user_history_present',
    'user_views_7d', 'user_item_views_7d', 'user_logcat_views_7d',
    'user_item_hours_since_view', 'user_logcat_view_share_7d',
    'user_logcat_hours_since_view', 'user_logcat_median_view_price_7d',
    'price_vs_user_logcat_median_7d',
]


def add_features(frame):
    frame = frame.copy()

    queries = frame['query'].fillna('').str.lower()
    titles = frame['title'].fillna('').str.lower()
    word_shares = []
    number_matches = []

    for query, title in zip(queries, titles):
        query_words = set(re.findall(r'\w+', query))
        title_words = set(re.findall(r'\w+', title))
        query_numbers = set(re.findall(r'\d+', query))
        title_numbers = set(re.findall(r'\d+', title))

        if query_words:
            word_shares.append(len(query_words & title_words) / len(query_words))
        else:
            word_shares.append(np.nan)

        if query_numbers:
            number_matches.append(len(query_numbers & title_numbers) / len(query_numbers))
        else:
            number_matches.append(np.nan)

    frame['query_words_in_title'] = np.array(word_shares, dtype='float32')
    frame['query_numbers_in_title'] = np.array(number_matches, dtype='float32')
    frame['query_missing'] = frame['query'].isna().astype('int8')
    frame['title_missing'] = frame['title'].isna().astype('int8')

    groups = frame.groupby('search_id', sort=False)
    median_price = groups['price'].transform('median').replace(0, np.nan)
    median_age = groups['item_age_days'].transform('median')
    frame['price_to_median'] = frame['price'] / median_price
    frame['age_from_median'] = frame['item_age_days'] - median_age
    frame['pctr_rank'] = groups['pctr'].rank(ascending=False, pct=True)
    frame['price_rank'] = groups['price'].rank(pct=True)
    frame['pctr_from_max'] = frame['pctr'] - groups['pctr'].transform('max')

    frame['item_viewed'] = (frame['user_item_views_7d'] > 0).astype('float32')
    frame.loc[frame['user_item_views_7d'].isna(), 'item_viewed'] = np.nan
    frame['item_view_time_missing'] = frame['user_item_hours_since_view'].isna().astype('int8')
    frame['category_view_time_missing'] = frame['user_logcat_hours_since_view'].isna().astype('int8')
    frame['item_views_per_hour'] = frame['user_item_views_7d'] / (1 + frame['user_item_hours_since_view'])
    return frame


def main():
    columns = ['search_id', 'item_id', 'query', 'title']
    columns += numeric_columns + categorical_columns
    data = pd.read_csv(
        data_dir / 'test.csv',
        usecols=columns,
        dtype={
            'search_id': 'string[pyarrow]',
            'item_id': 'string[pyarrow]',
            'query': 'string[pyarrow]',
            'title': 'string[pyarrow]',
        },
    )

    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors='raise').astype('float32')
        data[column] = data[column].replace([np.inf, -np.inf], np.nan)

    for column in categorical_columns:
        data[column] = data[column].astype('string').fillna('missing').astype(str)

    data = add_features(data)
    model = CatBoostRanker()
    model.load_model(str(model_path))
    scores = model.predict(data[model.feature_names_])

    if not np.isfinite(scores).all():
        raise ValueError('Прогноз содержит нечисловые или бесконечные значения')

    submission = data[['search_id', 'item_id']].copy()
    submission['score'] = scores
    submission.to_csv(output_path, index=False, mode='x')
    print('Сохранено прогнозов:', len(submission))
    print('Файл:', output_path)


if __name__ == '__main__':
    main()
