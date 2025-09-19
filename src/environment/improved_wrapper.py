"""
Improved Environment Wrapper for Franka Golf RL
Comprehensive observation preprocessing, reward shaping, and curriculum learning
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, Any, Optional
import math

from .observation_parser import ObservationParser

class ImprovedFrankaGolfWrapper(gym.Wrapper):
    """
    Improved wrapper for Franka Golf environment with:
    - Enhanced observation preprocessing
    - Sophisticated reward shaping
    - Curriculum learning
    - Better episode tracking
    """
    
    def __init__(self, env, **kwargs):
        super().__init__(env)
        
        # Initialize observation parser
        self.parser = ObservationParser()
        
        # Training state tracking
        self.episode_count = 0
        self.total_steps = 0
        self.episode_reward = 0.0
        self.episode_length = 0
        
        # Curriculum learning parameters
        self.curriculum_stage = 0
        self.curriculum_thresholds = [0.5, 1.0, 2.0, 5.0]  # Reward thresholds for curriculum stages
        self.curriculum_episodes = 50  # Episodes per curriculum stage
        
        # Reward shaping parameters
        self.reward_weights = {
            'distance_to_club': 2.0,
            'distance_to_ball': 1.5,
            'ball_to_hole': 3.0,
            'grasp_bonus': 5.0,
            'hit_bonus': 10.0,
            'success_bonus': 50.0,
            'velocity_penalty': 0.1,
            'time_penalty': 0.01
        }
        
        # Observation preprocessing parameters
        self.obs_history_length = 3
        self.obs_history = []
        
        # Performance tracking
        self.best_reward = -float('inf')
        self.success_count = 0
        self.grasp_count = 0
        self.hit_count = 0
        
        # Update observation space
        self._update_observation_space()
        
        print(f"🎯 Improved Franka Golf Wrapper initialized")
        print(f"📊 Observation space: {self.observation_space.shape}")
        print(f"🎮 Action space: {self.action_space.shape}")
    
    def _update_observation_space(self):
        """Update observation space to include enhanced features"""
        
        # Base observation: 31 dimensions
        base_obs_dim = 31
        
        # Enhanced features:
        # - Distance features (4)
        # - Progress indicators (4) 
        # - Velocity features (3)
        # - Relative positions (6)
        # - Task state indicators (3)
        # - History features (9 = 3 * obs_history_length)
        enhanced_features = 4 + 4 + 3 + 6 + 3 + (3 * self.obs_history_length)
        
        total_obs_dim = base_obs_dim + enhanced_features
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(total_obs_dim,),
            dtype=np.float32
        )
    
    def _preprocess_observation(self, obs: np.ndarray) -> np.ndarray:
        """Enhanced observation preprocessing"""
        
        # Parse base observation
        parsed = self.parser.parse(obs)
        distances = self.parser.get_distances(obs)
        progress = self.parser.get_task_progress(obs)
        
        # Get joint velocities (indices 9-17 in original obs)
        joint_velocities = obs[9:18]
        
        # Calculate relative positions
        ee_pos = parsed.joint_positions[:3]  # End-effector position from joint positions
        club_pos = parsed.club_position
        ball_pos = parsed.ball_position
        hole_pos = parsed.hole_position
        
        # Relative positions (normalized)
        ee_to_club_rel = club_pos - ee_pos
        ee_to_ball_rel = ball_pos - ee_pos
        ball_to_hole_rel = hole_pos - ball_pos
        
        # Enhanced features
        enhanced_features = [
            # Distance features (normalized)
            distances['ee_to_club'],
            distances['ball_to_hole'],
            distances['club_to_ball'],
            distances['ee_to_ball'],
            
            # Progress indicators
            progress['grasp_progress'],
            progress['ball_progress'],
            progress['is_grasped'],
            progress['ball_in_hole'],
            
            # Velocity features (magnitude and direction)
            np.linalg.norm(joint_velocities[:7]),  # Arm velocity magnitude
            np.linalg.norm(joint_velocities[7:]),  # Gripper velocity magnitude
            np.mean(np.abs(joint_velocities)),     # Average velocity
            
            # Relative positions (normalized)
            ee_to_club_rel[0], ee_to_club_rel[1], ee_to_club_rel[2],
            ee_to_ball_rel[0], ee_to_ball_rel[1], ee_to_ball_rel[2],
            
            # Task state indicators
            float(progress['is_grasped']),
            float(progress['ball_in_hole']),
            float(self.episode_length / 650.0),  # Episode progress
        ]
        
        # Add observation history
        if len(self.obs_history) > 0:
            # Use last 3 observations for history
            for i in range(min(self.obs_history_length, len(self.obs_history))):
                hist_obs = self.obs_history[-(i+1)]
                # Use key distances from history
                hist_distances = self.parser.get_distances(hist_obs)
                enhanced_features.extend([
                    hist_distances['ee_to_club'],
                    hist_distances['ball_to_hole'],
                    hist_distances['ee_to_ball']
                ])
        else:
            # Pad with zeros if no history
            enhanced_features.extend([0.0] * (3 * self.obs_history_length))
        
        # Normalize enhanced features
        enhanced_features = np.array(enhanced_features, dtype=np.float32)
        
        # Clip extreme values
        enhanced_features = np.clip(enhanced_features, -10.0, 10.0)
        
        # Concatenate with original observation
        enhanced_obs = np.concatenate([obs, enhanced_features])
        
        return enhanced_obs
    
    def _apply_reward_shaping(self, reward: float, obs: np.ndarray, info: Dict) -> float:
        """Sophisticated reward shaping"""
        
        parsed = self.parser.parse(obs)
        distances = self.parser.get_distances(obs)
        progress = self.parser.get_task_progress(obs)
        
        shaped_reward = reward  # Start with original reward
        
        # Distance-based rewards
        shaped_reward += self.reward_weights['distance_to_club'] * (1.0 - distances['ee_to_club'])
        shaped_reward += self.reward_weights['distance_to_ball'] * (1.0 - distances['ee_to_ball'])
        shaped_reward += self.reward_weights['ball_to_hole'] * (1.0 - distances['ball_to_hole'])
        
        # Task completion bonuses
        if progress['is_grasped'] and not hasattr(self, '_grasp_bonus_given'):
            shaped_reward += self.reward_weights['grasp_bonus']
            self._grasp_bonus_given = True
            self.grasp_count += 1
        
        if info.get('ball_hit', False) and not hasattr(self, '_hit_bonus_given'):
            shaped_reward += self.reward_weights['hit_bonus']
            self._hit_bonus_given = True
            self.hit_count += 1
        
        if info.get('success', False):
            shaped_reward += self.reward_weights['success_bonus']
            self.success_count += 1
        
        # Velocity penalty (encourage smooth movements)
        joint_velocities = obs[9:18]
        velocity_magnitude = np.linalg.norm(joint_velocities[:7])
        shaped_reward -= self.reward_weights['velocity_penalty'] * velocity_magnitude
        
        # Time penalty (encourage efficiency)
        shaped_reward -= self.reward_weights['time_penalty'] * self.episode_length
        
        # Curriculum learning adjustments
        if self.curriculum_stage < len(self.curriculum_thresholds):
            # Gradually increase difficulty
            difficulty_factor = 1.0 + (self.curriculum_stage * 0.2)
            shaped_reward *= difficulty_factor
        
        return shaped_reward
    
    def _update_curriculum(self):
        """Update curriculum stage based on performance"""
        
        if self.episode_count % self.curriculum_episodes == 0 and self.episode_count > 0:
            avg_reward = self.episode_reward / self.episode_length if self.episode_length > 0 else 0
            
            if (self.curriculum_stage < len(self.curriculum_thresholds) and 
                avg_reward > self.curriculum_thresholds[self.curriculum_stage]):
                
                self.curriculum_stage += 1
                print(f"🎓 Curriculum advanced to stage {self.curriculum_stage}")
                
                # Adjust reward weights for higher difficulty
                self.reward_weights['distance_to_club'] *= 1.2
                self.reward_weights['distance_to_ball'] *= 1.2
                self.reward_weights['ball_to_hole'] *= 1.2
    
    def reset(self, **kwargs):
        """Reset environment and wrapper state"""
        
        obs, info = self.env.reset(**kwargs)
        
        # Reset episode state
        self.episode_reward = 0.0
        self.episode_length = 0
        self._grasp_bonus_given = False
        self._hit_bonus_given = False
        
        # Update observation history
        self.obs_history = []
        
        # Preprocess observation
        enhanced_obs = self._preprocess_observation(obs)
        self.obs_history.append(obs)
        
        return enhanced_obs, info
    
    def step(self, action):
        """Take step with enhanced observation and reward processing"""
        
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Update episode tracking
        self.episode_reward += reward
        self.episode_length += 1
        self.total_steps += 1
        
        # Apply reward shaping
        shaped_reward = self._apply_reward_shaping(reward, obs, info)
        
        # Preprocess observation
        enhanced_obs = self._preprocess_observation(obs)
        self.obs_history.append(obs)
        
        # Keep only recent history
        if len(self.obs_history) > self.obs_history_length:
            self.obs_history.pop(0)
        
        # Update curriculum
        self._update_curriculum()
        
        # Update best reward
        if shaped_reward > self.best_reward:
            self.best_reward = shaped_reward
        
        # Episode end handling
        if terminated or truncated:
            self.episode_count += 1
            
            # Log episode statistics
            if self.episode_count % 10 == 0:
                success_rate = self.success_count / max(1, self.episode_count)
                grasp_rate = self.grasp_count / max(1, self.episode_count)
                hit_rate = self.hit_count / max(1, self.episode_count)
                
                print(f"📊 Episode {self.episode_count}: "
                      f"Reward={self.episode_reward:.2f}, "
                      f"Length={self.episode_length}, "
                      f"Success={success_rate:.2%}, "
                      f"Grasp={grasp_rate:.2%}, "
                      f"Hit={hit_rate:.2%}")
        
        return enhanced_obs, shaped_reward, terminated, truncated, info
    
    def get_observation_space(self):
        """Get the enhanced observation space"""
        return self.observation_space
    
    def get_info(self) -> Dict[str, Any]:
        """Get wrapper information"""
        return {
            "wrapper_type": "ImprovedFrankaGolfWrapper",
            "episode_count": self.episode_count,
            "total_steps": self.total_steps,
            "curriculum_stage": self.curriculum_stage,
            "best_reward": self.best_reward,
            "success_count": self.success_count,
            "grasp_count": self.grasp_count,
            "hit_count": self.hit_count,
            "observation_space": self.observation_space.shape,
            "reward_weights": self.reward_weights.copy()
        }
