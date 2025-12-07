"""
Social Media Viral Prediction Web App
Flask application for predicting post virality
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import os
from viral_predictor import ViralPredictor

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Load model on startup
predictor = ViralPredictor()
if os.path.exists('models'):
    predictor.load()
else:
    print("Warning: Model not found. Please train the model first.")

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle single post prediction"""
    try:
        data = request.json
        
        # Validate required fields
        required_fields = [
            'platform', 'content_type', 'follower_count', 'account_age_days',
            'previous_posts_count', 'post_length', 'hashtag_count', 
            'mention_count', 'has_link', 'hour_posted', 'day_of_week', 'sentiment_score'
        ]
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Convert numeric fields
        numeric_fields = [
            'follower_count', 'account_age_days', 'previous_posts_count',
            'post_length', 'hashtag_count', 'mention_count', 'has_link',
            'hour_posted', 'day_of_week', 'sentiment_score'
        ]
        
        for field in numeric_fields:
            try:
                if field in ['has_link', 'hour_posted', 'day_of_week', 'hashtag_count', 'mention_count']:
                    data[field] = int(data[field])
                else:
                    data[field] = float(data[field])
            except ValueError:
                return jsonify({'error': f'Invalid value for {field}'}), 400
        
        # Make prediction
        result = predictor.predict(data)
        
        # Add input data to result for display
        result['input'] = data
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict-batch', methods=['POST'])
def predict_batch():
    """Handle batch prediction from CSV upload"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'File must be a CSV'}), 400
        
        # Read CSV
        df = pd.read_csv(file)
        
        # Validate required columns
        required_cols = [
            'platform', 'content_type', 'follower_count', 'account_age_days',
            'previous_posts_count', 'post_length', 'hashtag_count', 
            'mention_count', 'has_link', 'hour_posted', 'day_of_week', 'sentiment_score'
        ]
        
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            return jsonify({'error': f'Missing columns: {", ".join(missing_cols)}'}), 400
        
        # Make predictions
        result_df = predictor.predict_batch(df)
        
        # Calculate statistics
        stats = {
            'total_posts': len(result_df),
            'predicted_viral': int(result_df['predicted_viral'].sum()),
            'predicted_not_viral': int((1 - result_df['predicted_viral']).sum()),
            'avg_viral_probability': float(result_df['viral_probability'].mean()),
            'max_viral_probability': float(result_df['viral_probability'].max()),
            'min_viral_probability': float(result_df['viral_probability'].min())
        }
        
        # Get top predictions
        top_posts = result_df.nlargest(10, 'viral_probability')[
            ['platform', 'content_type', 'viral_probability', 'predicted_viral']
        ].to_dict('records')
        
        return jsonify({
            'stats': stats,
            'top_posts': top_posts,
            'success': True
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model-info', methods=['GET'])
def model_info():
    """Return model information and metrics"""
    try:
        return jsonify({
            'metrics': predictor.metrics,
            'features': predictor.feature_names,
            'model_type': 'Random Forest Classifier'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Social Media Viral Prediction App")
    print("="*60)
    print("Starting server at http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
