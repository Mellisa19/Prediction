"""
Viral Prediction Model
Machine learning model to predict if a social media post will go viral
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
import joblib
import json
import os

class ViralPredictor:
    """
    Social Media Viral Prediction Model
    """
    
    def __init__(self):
        self.model = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_names = []
        self.categorical_features = ['platform', 'content_type']
        self.metrics = {}
        
    def prepare_features(self, df, fit=False):
        """
        Prepare features for training or prediction
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        fit : bool
            Whether to fit encoders (True for training, False for prediction)
            
        Returns:
        --------
        np.array
            Feature matrix
        """
        df = df.copy()
        
        # Encode categorical features
        for col in self.categorical_features:
            if col in df.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col])
                else:
                    # Handle unseen categories
                    if col in self.label_encoders:
                        # Map unknown categories to a default value
                        known_classes = set(self.label_encoders[col].classes_)
                        df[col] = df[col].apply(lambda x: x if x in known_classes else self.label_encoders[col].classes_[0])
                        df[col] = self.label_encoders[col].transform(df[col])
        
        # Select features for model
        feature_cols = [
            'follower_count', 'account_age_days', 'previous_posts_count',
            'post_length', 'hashtag_count', 'mention_count', 'has_link',
            'hour_posted', 'day_of_week', 'sentiment_score'
        ]
        
        # Add encoded categorical features
        if 'platform' in df.columns:
            feature_cols.append('platform')
        if 'content_type' in df.columns:
            feature_cols.append('content_type')
        
        if fit:
            self.feature_names = feature_cols
        
        X = df[feature_cols].values
        
        # Scale features
        if fit:
            X = self.scaler.fit_transform(X)
        else:
            X = self.scaler.transform(X)
            
        return X
    
    def train(self, df, test_size=0.2, random_state=42):
        """
        Train the viral prediction model
        
        Parameters:
        -----------
        df : pd.DataFrame
            Training dataframe with 'is_viral' column
        test_size : float
            Proportion for test set
        random_state : int
            Random seed
            
        Returns:
        --------
        dict
            Training metrics
        """
        print("Preparing features...")
        X = self.prepare_features(df, fit=True)
        y = df['is_viral'].values
        
        # Split data with stratification
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        print(f"Viral ratio - Train: {y_train.mean():.2%}, Test: {y_test.mean():.2%}")
        
        # Train Random Forest Classifier
        print("\nTraining Random Forest Classifier...")
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight='balanced',  # Handle class imbalance
            random_state=random_state,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate on test set
        print("\nEvaluating model...")
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        self.metrics = {
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'test_size': len(X_test),
            'train_size': len(X_train)
        }
        
        print(f"\n{'='*50}")
        print("Model Performance:")
        print(f"{'='*50}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"ROC-AUC Score: {roc_auc:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Not Viral', 'Viral']))
        
        print(f"\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        print(f"{'='*50}")
        
        # Feature importance
        print("\nTop 10 Most Important Features:")
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(feature_importance.head(10).to_string(index=False))
        
        return self.metrics
    
    def predict(self, post_data):
        """
        Predict if a post will go viral
        
        Parameters:
        -----------
        post_data : dict or pd.DataFrame
            Post features
            
        Returns:
        --------
        dict
            Prediction results with probability
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() or load() first.")
        
        # Convert to DataFrame if dict
        if isinstance(post_data, dict):
            df = pd.DataFrame([post_data])
        else:
            df = post_data.copy()
        
        # Prepare features
        X = self.prepare_features(df, fit=False)
        
        # Make prediction
        prediction = self.model.predict(X)[0]
        probability = self.model.predict_proba(X)[0]
        
        return {
            'is_viral': bool(prediction),
            'viral_probability': float(probability[1]),
            'non_viral_probability': float(probability[0]),
            'confidence': float(max(probability))
        }
    
    def predict_batch(self, df):
        """
        Predict virality for multiple posts
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with post features
            
        Returns:
        --------
        pd.DataFrame
            Original DataFrame with predictions added
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() or load() first.")
        
        result_df = df.copy()
        
        # Prepare features
        X = self.prepare_features(df, fit=False)
        
        # Make predictions
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)[:, 1]
        
        result_df['predicted_viral'] = predictions
        result_df['viral_probability'] = probabilities
        
        return result_df
    
    def save(self, model_dir='models'):
        """Save model and preprocessors"""
        os.makedirs(model_dir, exist_ok=True)
        
        # Save model
        joblib.dump(self.model, os.path.join(model_dir, 'viral_model.pkl'))
        
        # Save preprocessors
        joblib.dump(self.scaler, os.path.join(model_dir, 'scaler.pkl'))
        joblib.dump(self.label_encoders, os.path.join(model_dir, 'label_encoders.pkl'))
        
        # Save metadata
        metadata = {
            'feature_names': self.feature_names,
            'categorical_features': self.categorical_features,
            'metrics': self.metrics
        }
        with open(os.path.join(model_dir, 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✅ Model saved to {model_dir}/")
    
    def load(self, model_dir='models'):
        """Load model and preprocessors"""
        self.model = joblib.load(os.path.join(model_dir, 'viral_model.pkl'))
        self.scaler = joblib.load(os.path.join(model_dir, 'scaler.pkl'))
        self.label_encoders = joblib.load(os.path.join(model_dir, 'label_encoders.pkl'))
        
        # Load metadata
        with open(os.path.join(model_dir, 'metadata.json'), 'r') as f:
            metadata = json.load(f)
            self.feature_names = metadata['feature_names']
            self.categorical_features = metadata['categorical_features']
            self.metrics = metadata.get('metrics', {})
        
        print(f"✅ Model loaded from {model_dir}/")
        return self

def main():
    """Train and save the model"""
    print("Loading dataset...")
    df = pd.read_csv('DATASET/social_media_posts.csv')
    
    print(f"Dataset loaded: {len(df)} posts")
    print(f"Viral posts: {df['is_viral'].sum()} ({df['is_viral'].mean()*100:.1f}%)")
    
    # Initialize and train model
    predictor = ViralPredictor()
    metrics = predictor.train(df)
    
    # Save model
    predictor.save()
    
    print("\n" + "="*50)
    print("Testing prediction on sample post...")
    print("="*50)
    
    # Test prediction
    sample_post = {
        'platform': 'Instagram',
        'content_type': 'video',
        'follower_count': 50000,
        'account_age_days': 730,
        'previous_posts_count': 500,
        'post_length': 120,
        'hashtag_count': 8,
        'mention_count': 2,
        'has_link': 0,
        'hour_posted': 18,
        'day_of_week': 5,
        'sentiment_score': 0.8
    }
    
    result = predictor.predict(sample_post)
    print(f"\nSample Post Features:")
    for key, value in sample_post.items():
        print(f"  {key}: {value}")
    
    print(f"\nPrediction Result:")
    print(f"  Will go viral: {'YES ✨' if result['is_viral'] else 'NO'}")
    print(f"  Viral probability: {result['viral_probability']*100:.1f}%")
    print(f"  Confidence: {result['confidence']*100:.1f}%")

if __name__ == "__main__":
    main()
