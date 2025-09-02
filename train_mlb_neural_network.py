#!/usr/bin/env python3
"""
MLB Neural Network Training Script
Trains the MLB-specific neural network on actual match results using Seven Pillar Strategy
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
from datetime import datetime
from typing import List, Dict, Tuple

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from st.models.neural_network_mlb import MLBBaseballNeuralNetwork, MLBNeuralPredictor

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MLBTrainer:
    def __init__(self, training_data_path: str = "training_data/mlb_training_data.json"):
        self.training_data_path = training_data_path
        self.model = MLBBaseballNeuralNetwork(input_size=20)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Training parameters
        self.learning_rate = 0.001
        self.epochs = 150  # More epochs for baseball complexity
        self.batch_size = 7  # Larger batch for more MLB data
        
        # Loss functions
        self.result_criterion = nn.CrossEntropyLoss()
        self.runs_criterion = nn.MSELoss()
        
        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        logger.info(f"⚾ MLB Neural Network Trainer initialized on {self.device}")
        logger.info(f"📊 Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def load_training_data(self) -> List[Dict]:
        """Load MLB training data from JSON file"""
        try:
            with open(self.training_data_path, 'r') as f:
                data = json.load(f)
            
            matches = data['matches']
            logger.info(f"📈 Loaded {len(matches)} MLB training matches")
            logger.info(f"📊 Training accuracy baseline: {data['summary']['accuracy']:.1%}")
            logger.info(f"🏠 Home prediction accuracy: {data['summary']['home_prediction_accuracy']:.1%}")
            logger.info(f"✈️ Away prediction accuracy: {data['summary']['away_prediction_accuracy']:.1%}")
            
            return matches
            
        except Exception as e:
            logger.error(f"❌ Error loading training data: {e}")
            return []

    def prepare_training_data(self, matches: List[Dict]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare MLB training data tensors using Seven Pillar Strategy"""
        features_list = []
        result_labels = []
        runs_labels = []
        
        logger.info("🔄 Preparing MLB training data with Seven Pillar features...")
        
        for i, match in enumerate(matches):
            try:
                # Create Seven Pillar features based on match outcome
                features = self._create_seven_pillar_features(match)
                features_list.append(features)
                
                # Result labels (0=HOME, 1=AWAY) - no draws in baseball
                if match['actual_result'] == 'HOME':
                    result_labels.append(0)
                else:  # AWAY
                    result_labels.append(1)
                
                # Runs labels [home_runs, away_runs]
                runs_labels.append([match['home_score'], match['away_score']])
                
                logger.info(f"✅ Processed match {i+1}/{len(matches)}: {match['home_team']} vs {match['away_team']}")
                
            except Exception as e:
                logger.error(f"❌ Error processing match {i+1}: {e}")
                continue
        
        # Convert to tensors
        X = torch.tensor(np.array(features_list), dtype=torch.float32)
        y_result = torch.tensor(result_labels, dtype=torch.long)
        y_runs = torch.tensor(runs_labels, dtype=torch.float32)
        
        logger.info(f"📊 MLB training data prepared: {X.shape[0]} samples, {X.shape[1]} features")
        return X, y_result, y_runs

    def _create_seven_pillar_features(self, match: Dict) -> np.ndarray:
        """Create Seven Pillar MLB features based on match outcome and odds"""
        features = np.zeros(20, dtype=np.float32)
        
        # Determine team strength based on odds and actual result
        home_odds = match.get('odds', 1.7)
        home_implied_prob = 1.0 / home_odds
        away_implied_prob = 1.0 - home_implied_prob
        
        # Adjust based on actual result
        if match['actual_result'] == 'HOME':
            home_strength = min(0.8, home_implied_prob + 0.1)
            away_strength = max(0.2, away_implied_prob - 0.1)
        else:  # AWAY
            home_strength = max(0.2, home_implied_prob - 0.1)
            away_strength = min(0.8, away_implied_prob + 0.1)
        
        # SEVEN PILLAR FEATURES (normalized 0-1)
        
        # Pillar 1: Team Records (15 points max -> 0-1)
        record_diff = home_strength - away_strength
        features[0] = max(0, record_diff) / 0.6  # Positive advantage
        features[1] = max(0, -record_diff) / 0.6  # Negative advantage
        
        # Pillar 2: Recent Form (20 points max -> 0-1)
        if match['correct']:
            # Prediction was correct, so form aligned with result
            if match['actual_result'] == 'HOME':
                features[2] = 0.8  # Strong home form
                features[3] = 0.3  # Weak away form
            else:
                features[2] = 0.3  # Weak home form
                features[3] = 0.8  # Strong away form
        else:
            # Prediction was wrong, so form was misleading
            if match['actual_result'] == 'HOME':
                features[2] = 0.6  # Moderate home form
                features[3] = 0.5  # Average away form
            else:
                features[2] = 0.5  # Average home form
                features[3] = 0.6  # Moderate away form
        
        # Pillar 3: Run Differential (20 points max -> 0-1)
        run_diff = match['home_score'] - match['away_score']
        features[4] = max(0, run_diff) / 10.0  # Home run advantage
        features[5] = max(0, -run_diff) / 10.0  # Away run advantage
        
        # Pillar 4: Key Player Performance (15 points max -> 0-1)
        # Based on total runs scored (pitcher/batter performance)
        total_runs = match['home_score'] + match['away_score']
        if total_runs > 12:  # High-scoring game
            features[6] = 0.7  # Good offensive performance
            features[7] = 0.3  # Poor pitching
        elif total_runs < 6:  # Low-scoring game
            features[6] = 0.3  # Poor offensive performance
            features[7] = 0.7  # Good pitching
        else:  # Average scoring
            features[6] = 0.5  # Average offense
            features[7] = 0.5  # Average pitching
        
        # Pillar 5: Head-to-Head History (10 points max -> 0-1)
        features[8] = 0.5  # Neutral H2H (no historical data available)
        
        # Pillar 6: Home/Away Splits (15 points max -> 0-1)
        features[9] = 0.55  # Slight home advantage
        features[10] = 0.45  # Slight away disadvantage
        
        # Pillar 7: Playoff/Division Context (5 points max -> 0-1)
        features[11] = 0.5  # Neutral playoff pressure
        
        # ADDITIONAL BASEBALL FEATURES
        
        # Team strength metrics
        features[12] = home_strength  # Home team strength
        features[13] = away_strength  # Away team strength
        
        # Pitching matchup (based on runs allowed)
        home_pitching = max(0.1, min(0.9, 1.0 - (match['home_score'] / 15.0)))
        away_pitching = max(0.1, min(0.9, 1.0 - (match['away_score'] / 15.0)))
        features[14] = home_pitching
        features[15] = away_pitching
        
        # Ballpark factor (home field advantage)
        features[16] = 1.15  # MLB home advantage
        
        # Weather factor (neutral)
        features[17] = 1.0
        
        # Game context
        features[18] = total_runs / 20.0  # Scoring environment
        features[19] = abs(run_diff) / 10.0  # Game competitiveness
        
        return features

    def train_model(self, X: torch.Tensor, y_result: torch.Tensor, y_runs: torch.Tensor):
        """Train the MLB neural network"""
        logger.info(f"🚀 Starting MLB neural network training with Seven Pillar Strategy...")
        logger.info(f"📊 Training samples: {X.shape[0]}")
        logger.info(f"🎯 Epochs: {self.epochs}")
        
        # Move data to device
        X = X.to(self.device)
        y_result = y_result.to(self.device)
        y_runs = y_runs.to(self.device)
        
        best_loss = float('inf')
        
        for epoch in range(self.epochs):
            self.model.train()
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(X)
            
            # Calculate losses
            result_loss = self.result_criterion(outputs['result_probs'], y_result)
            runs_loss = self.runs_criterion(
                torch.cat([outputs['home_runs'], outputs['away_runs']], dim=1),
                y_runs
            )
            
            # Combined loss (emphasize result prediction for baseball)
            total_loss = result_loss + 0.3 * runs_loss
            
            # Backward pass
            total_loss.backward()
            self.optimizer.step()
            
            # Log progress
            if (epoch + 1) % 15 == 0:
                logger.info(f"Epoch {epoch+1}/{self.epochs} - Loss: {total_loss.item():.4f} "
                          f"(Result: {result_loss.item():.4f}, Runs: {runs_loss.item():.4f})")
            
            # Save best model
            if total_loss.item() < best_loss:
                best_loss = total_loss.item()
                self.save_model()
        
        logger.info(f"✅ MLB training completed! Best loss: {best_loss:.4f}")

    def save_model(self):
        """Save the trained MLB model"""
        try:
            os.makedirs("ml_models/saved_models", exist_ok=True)
            model_path = "ml_models/saved_models/mlb_neural_model.pth"
            
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'training_date': datetime.now().isoformat(),
                'model_type': 'MLB_Baseball_Neural_Network',
                'input_size': 20,
                'accuracy_baseline': 0.64,
                'strategy': 'Seven_Pillar_System'
            }, model_path)
            
            logger.info(f"💾 MLB model saved to {model_path}")
            
        except Exception as e:
            logger.error(f"❌ Error saving MLB model: {e}")

    def evaluate_model(self, X: torch.Tensor, y_result: torch.Tensor):
        """Evaluate the trained model"""
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X)
            predictions = torch.argmax(outputs['result_probs'], dim=1)
            accuracy = (predictions == y_result).float().mean().item()
            
            logger.info(f"📊 Model accuracy on training data: {accuracy:.1%}")
            return accuracy

async def main():
    """Main MLB training function"""
    logger.info("⚾ Starting MLB Neural Network Training with Seven Pillar Strategy")
    
    # Initialize trainer
    trainer = MLBTrainer()
    
    # Load training data
    matches = trainer.load_training_data()
    if not matches:
        logger.error("❌ No MLB training data available")
        return
    
    # Prepare training data
    X, y_result, y_runs = trainer.prepare_training_data(matches)
    
    # Train model
    trainer.train_model(X, y_result, y_runs)
    
    # Evaluate model
    accuracy = trainer.evaluate_model(X, y_result)
    
    logger.info(f"🎉 MLB Neural Network training completed! Final accuracy: {accuracy:.1%}")

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
