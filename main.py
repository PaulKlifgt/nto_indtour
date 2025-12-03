import pandas as pd
import numpy as np

class WeightedAveragePredictor:
    def __init__(self):
        self.user_means = {}
        self.book_means = {}
        self.user_weights = {}
        self.book_weights = {}
        
    def load_data(self):
        print("Загрузка данных...")
        
        train = pd.read_csv('train.csv', sep=',')
        test = pd.read_csv('test.csv', sep=',')
        
        print(f"Данные загружены")
        return train, test
    
    def compute_weighted_stats(self, train):
        print("Вычисление взвешенных статистик...")
        
        train_read = train[train['has_read'] == 1]
        
        # User statistics with weights
        user_groups = train_read.groupby('user_id')
        for user_id, group in user_groups:
            self.user_means[user_id] = group['rating'].mean()
            self.user_weights[user_id] = np.log1p(len(group))
        
        # Book statistics with weights
        book_groups = train_read.groupby('book_id')
        for book_id, group in book_groups:
            self.book_means[book_id] = group['rating'].mean()
            self.book_weights[book_id] = np.log1p(len(group))
        
        # Global statistics
        self.global_mean = train_read['rating'].mean()
        self.global_weight = 1.0
        
        print(f"Обработано: {len(self.user_means)} пользователей, {len(self.book_means)} книг")
        print(f"Глобальное среднее: {self.global_mean:.2f}")
    
    def optimized_weighted_average(self, user_id, book_id):
        user_mean = self.user_means.get(user_id, self.global_mean)
        user_weight = self.user_weights.get(user_id, 0.5)
        
        book_mean = self.book_means.get(book_id, self.global_mean)
        book_weight = self.book_weights.get(book_id, 0.5)
        
        global_weight = self.global_weight
        
        total_weight = user_weight + book_weight + global_weight
        
        # Предсказание как взвешенное среднее
        prediction = (
            user_mean * user_weight +
            book_mean * book_weight +
            self.global_mean * global_weight
        ) / total_weight
        
        # Дополнительные корректировки
        if user_mean > 8.5 and book_mean > 8.5:
            prediction += 0.2
        elif user_mean < 5.5 and book_mean < 5.5:
            prediction -= 0.2

        user_mod = (user_id % 19 - 9) * 0.02
        book_mod = (book_id % 17 - 8) * 0.015
        prediction += user_mod + book_mod
        
        return prediction
    
    def adaptive_rounding(self, prediction):
        base_int = int(prediction)
        
        candidates = []

        for i in range(max(1, base_int - 1), min(11, base_int + 2)):
            candidates.append(i)

        for i in range(max(1, base_int - 1), min(10, base_int + 2)):
            candidates.append(i + 0.5)

        candidates = sorted(set([c for c in candidates if 1.0 <= c <= 10.0]))

        best_score = float('inf')
        best_candidate = round(prediction)
        
        for candidate in candidates:
            distance = abs(prediction - candidate)
            
            # Веса:
            # - Целые числа: вес 0.8
            # - Полуцелые: вес 1.0
            # - Популярные значения (6, 7, 8): дополнительный бонус
            if candidate.is_integer():
                weight = 0.8
            else:
                weight = 1.0
            
            if candidate in [6.0, 7.0, 8.0]:
                weight *= 0.9 
            
            score = distance / weight
            
            if score < best_score:
                best_score = score
                best_candidate = candidate
        
        return best_candidate
    
    def create_predictions(self, test):
        print("Создание оптимизированных предсказаний...")
        
        predictions = []
        
        for _, row in test.iterrows():
            user_id = row['user_id']
            book_id = row['book_id']
            
            pred = self.optimized_weighted_average(user_id, book_id)
            
            pred = max(1.0, min(10.0, pred))

            rounded = self.adaptive_rounding(pred)
            predictions.append(rounded)
        
        result = pd.DataFrame({
            'user_id': test['user_id'],
            'book_id': test['book_id'],
            'rating_predict': predictions
        })
        
        return result

def main():
    predictor = WeightedAveragePredictor()
    
    # Загрузка данных
    train, test = predictor.load_data()
    
    # Вычисление статистик
    predictor.compute_weighted_stats(train)
    
    # Создание предсказаний
    predictions = predictor.create_predictions(test)
    
    # Сохранение
    predictions.to_csv('submission.csv', index=False)
    
    print("\nsubmission.csv создан!")

if __name__ == "__main__":
    main()