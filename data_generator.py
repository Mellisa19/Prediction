"""
Social Media Data Generator
Generates synthetic social media post data with realistic engagement patterns
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_social_media_data(n_samples=5000):
    """
    Generate synthetic social media post data
    
    Parameters:
    -----------
    n_samples : int
        Number of posts to generate
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with social media post features
    """
    
    data = []
    
    # Define realistic distributions
    platforms = ['Twitter', 'Instagram', 'Facebook', 'LinkedIn', 'TikTok']
    content_types = ['text', 'image', 'video', 'link', 'poll']
    
    for i in range(n_samples):
        # Platform and content type
        platform = random.choice(platforms)
        content_type = random.choice(content_types)
        
        # User characteristics
        follower_count = int(np.random.lognormal(mean=7, sigma=2))  # Log-normal distribution
        follower_count = max(100, min(follower_count, 1000000))  # Cap between 100 and 1M
        
        account_age_days = int(np.random.gamma(shape=2, scale=365))  # Account age
        account_age_days = max(30, min(account_age_days, 3650))  # Between 1 month and 10 years
        
        previous_posts_count = int(np.random.gamma(shape=3, scale=500))
        previous_posts_count = max(10, min(previous_posts_count, 50000))
        
        # Post characteristics
        post_length = int(np.random.normal(loc=150, scale=100))
        post_length = max(10, min(post_length, 2000))
        
        hashtag_count = int(np.random.poisson(lam=3))
        hashtag_count = min(hashtag_count, 30)
        
        mention_count = int(np.random.poisson(lam=1.5))
        mention_count = min(mention_count, 20)
        
        has_link = np.random.choice([0, 1], p=[0.6, 0.4])
        
        # Temporal features
        hour_posted = int(np.random.normal(loc=14, scale=5))  # Peak around 2 PM
        hour_posted = hour_posted % 24
        
        day_of_week = random.randint(0, 6)  # 0 = Monday, 6 = Sunday
        
        # Engagement base (depends on follower count and content quality)
        engagement_base = follower_count * 0.001  # Base 0.1% engagement rate
        
        # Boost factors
        content_multiplier = {
            'video': 2.5,
            'image': 1.8,
            'poll': 1.5,
            'link': 1.2,
            'text': 1.0
        }[content_type]
        
        # Time multiplier (posts at optimal times get more engagement)
        optimal_hours = [12, 13, 14, 18, 19, 20]
        time_multiplier = 1.5 if hour_posted in optimal_hours else 1.0
        
        # Weekend boost
        weekend_multiplier = 1.3 if day_of_week in [5, 6] else 1.0
        
        # Hashtag boost (but diminishing returns)
        hashtag_multiplier = 1 + (hashtag_count * 0.05) if hashtag_count <= 10 else 1.3
        
        # Calculate engagement with randomness
        quality_factor = np.random.lognormal(mean=0, sigma=1.2)  # Random quality
        total_multiplier = content_multiplier * time_multiplier * weekend_multiplier * hashtag_multiplier * quality_factor
        
        expected_engagement = engagement_base * total_multiplier
        
        # Generate individual metrics
        # Likes: highest portion
        likes = int(np.random.poisson(lam=expected_engagement * 0.7))
        
        # Shares: medium portion
        shares = int(np.random.poisson(lam=expected_engagement * 0.2))
        
        # Comments: smallest portion
        comments = int(np.random.poisson(lam=expected_engagement * 0.1))
        
        # Total engagement
        total_engagement = likes + shares + comments
        
        # Engagement rate
        engagement_rate = (total_engagement / follower_count) * 100 if follower_count > 0 else 0
        
        # Sentiment score (simplified)
        sentiment_score = np.random.normal(loc=0.5, scale=0.3)
        sentiment_score = max(0, min(sentiment_score, 1))
        
        # Virality score (simplified measure for labeling)
        virality_score = (
            (likes * 1.0) + 
            (shares * 3.0) +  # Shares weighted more heavily
            (comments * 2.0) +
            (hashtag_count * 10) +
            (engagement_rate * 100)
        )
        
        data.append({
            'post_id': f'POST_{i:05d}',
            'platform': platform,
            'content_type': content_type,
            'follower_count': follower_count,
            'account_age_days': account_age_days,
            'previous_posts_count': previous_posts_count,
            'post_length': post_length,
            'hashtag_count': hashtag_count,
            'mention_count': mention_count,
            'has_link': has_link,
            'hour_posted': hour_posted,
            'day_of_week': day_of_week,
            'likes': likes,
            'shares': shares,
            'comments': comments,
            'total_engagement': total_engagement,
            'engagement_rate': round(engagement_rate, 4),
            'sentiment_score': round(sentiment_score, 3),
            'virality_score': round(virality_score, 2)
        })
    
    df = pd.DataFrame(data)
    
    # Create viral label: top 20% by virality score
    viral_threshold = df['virality_score'].quantile(0.80)
    df['is_viral'] = (df['virality_score'] >= viral_threshold).astype(int)
    
    return df

def main():
    """Generate and save dataset"""
    print("Generating synthetic social media dataset...")
    
    # Generate data
    df = generate_social_media_data(n_samples=5000)
    
    # Display statistics
    print(f"\nDataset Statistics:")
    print(f"Total posts: {len(df)}")
    print(f"Viral posts: {df['is_viral'].sum()} ({df['is_viral'].mean()*100:.1f}%)")
    print(f"Non-viral posts: {(1-df['is_viral']).sum()} ({(1-df['is_viral']).mean()*100:.1f}%)")
    
    print(f"\nPlatform distribution:")
    print(df['platform'].value_counts())
    
    print(f"\nContent type distribution:")
    print(df['content_type'].value_counts())
    
    print(f"\nEngagement statistics:")
    print(df[['likes', 'shares', 'comments', 'total_engagement']].describe())
    
    # Save to CSV
    output_path = 'DATASET/social_media_posts.csv'
    df.to_csv(output_path, index=False)
    print(f"\n✅ Dataset saved to: {output_path}")
    
    # Create a smaller sample for testing
    sample_df = df.sample(n=100, random_state=42)
    sample_path = 'DATASET/sample_posts.csv'
    sample_df.to_csv(sample_path, index=False)
    print(f"✅ Sample dataset saved to: {sample_path}")
    
    return df

if __name__ == "__main__":
    df = main()
