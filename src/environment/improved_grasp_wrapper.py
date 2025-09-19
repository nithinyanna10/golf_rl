#!/usr/bin/env python3
"""
Improved Grasp Wrapper
Enhanced version with stronger grasping incentives
"""

import numpy as np
import gymnasium as gym
from typing import Dict, Tuple, Any
from gymnasium import spaces

from environment.balanced_smooth_wrapper import BalancedSmoothFrankaGolfWrapper
from environment.observation_parser import ObservationParser

class ImprovedGraspWrapper(BalancedSmoothFrankaGolfWrapper):
    """
    Enhanced wrapper with stronger grasping incentives
    """
    
    def __init__(self, env):
        super().__init__(env)
        
        # Enhanced grasping parameters
        self.GRASP_DISTANCE_THRESHOLD = 0.05  # 5cm - closer threshold for grasping
        self.GRASP_REWARD_MULTIPLIER = 3.0    # 3x stronger grasp rewards
        self.APPROACH_REWARD_MULTIPLIER = 2.0 # 2x stronger approach rewards
        self.GRIPPER_CLOSE_BONUS = 2.0        # Bonus for closing gripper when close
        
        # Grasping state tracking
        self.close_to_club = False
        self.gripper_closed_near_club = False
        self.grasp_attempts = 0
        self.last_grasp_attempt_step = 0
        
        print("🎯 Improved Grasp Wrapper initialized (enhanced grasping incentives)")
    
    def _apply_stage_a_rewards(self, reward: float, obs: np.ndarray, info: Dict) -> float:
        """Enhanced Stage-A rewards with stronger grasping incentives"""
        
        parsed = self.parser.parse(obs)
        distances = self.parser.get_distances(obs)
        progress = self.parser.get_task_progress(obs)
        
        # Get positions for reward calculation
        ee_pos = parsed.joint_positions[:3]
        club_pos = parsed.club_position
        
        # Calculate grasp-related metrics
        d = distances['ee_to_club']  # Distance to grip
        
        # Enhanced distance-based rewards
        if d < self.GRASP_DISTANCE_THRESHOLD:
            # Very close to club - strong attraction
            distance_reward = self.APPROACH_REWARD_MULTIPLIER * (1.0 / (1e-3 + d))
            self.close_to_club = True
        else:
            # Normal distance attraction
            distance_reward = 1.0 / (1e-3 + d)
            self.close_to_club = False
        
        # Enhanced orientation alignment
        if d < 0.15:  # Within 15cm
            align = 0.8  # Stronger alignment reward
        elif d < 0.25:  # Within 25cm
            align = 0.4  # Medium alignment reward
        else:
            align = 0.0
        
        # Enhanced contact detection
        contact = 1.0 if progress['is_grasped'] else 0.0
        
        # Enhanced grasp detection with multiplier
        grasped = self.GRASP_REWARD_MULTIPLIER if progress['is_grasped'] else 0.0
        
        # Enhanced lift detection
        lifted = 1.5 if (progress['is_grasped'] and club_pos[2] > 0.03) else 0.0
        
        # NEW: Gripper close bonus when near club
        gripper_close_bonus = 0.0
        if self.close_to_club and self.gripper_state < 0:  # Gripper is closed
            gripper_close_bonus = self.GRIPPER_CLOSE_BONUS
            if not self.gripper_closed_near_club:
                self.grasp_attempts += 1
                self.gripper_closed_near_club = True
                self.last_grasp_attempt_step = self.episode_length
        
        # NEW: Progressive reward for staying close to club
        proximity_bonus = 0.0
        if self.close_to_club:
            proximity_bonus = 0.5  # Small bonus for staying close
        
        # Enhanced Stage-A reward formula
        r_extra = (
            distance_reward              # Distance attractor (enhanced)
            + 0.3 * align               # Orientation alignment (enhanced)
            + 0.8 * contact             # Both-finger contact (enhanced)
            + grasped                   # Binary grasp (3x stronger)
            + lifted                    # Lifted a bit (enhanced)
            + gripper_close_bonus       # NEW: Gripper close bonus
            + proximity_bonus           # NEW: Proximity bonus
        )
        
        # Update consecutive grasp tracking
        if progress['is_grasped']:
            self.consecutive_grasp_steps += 1
            if not self.grasped_this_episode:
                self.grasped_this_episode = True
                self.grasp_count += 1
        else:
            self.consecutive_grasp_steps = 0
            self.gripper_closed_near_club = False
        
        # Check for grasp latch trigger
        if contact and not self.latched:
            self.latched = True
            self.latch_steps = 30
        
        return reward + r_extra
    
    def _scale_action(self, action: np.ndarray, ee_pos: np.ndarray, club_pos: np.ndarray) -> np.ndarray:
        """Enhanced action scaling with better gripper control"""
        
        out = action.copy()
        
        # Distance-based position scaling
        d = np.linalg.norm(ee_pos - club_pos)
        
        if d <= self.DIST_NEAR:
            pos_scale = self.POS_NEAR
            # When very close, allow smaller movements for precision
            if d < self.GRASP_DISTANCE_THRESHOLD:
                pos_scale *= 0.5  # Even smaller movements when very close
        else:
            pos_scale = self.POS_FAR
        
        out[0:3] *= pos_scale
        out[3:6] *= self.ROT_SCALE
        
        # Enhanced gripper control
        gripper_intent = action[6]
        
        # More aggressive gripper control when close to club
        if self.close_to_club:
            # Lower thresholds when close to club
            if gripper_intent > 0.1:  # Slightly positive
                self.gripper_state = 1.0  # Open
            elif gripper_intent < -0.1:  # Slightly negative
                self.gripper_state = -1.0  # Close
        else:
            # Normal thresholds when far from club
            if gripper_intent > 0.2:
                self.gripper_state = 1.0
            elif gripper_intent < -0.2:
                self.gripper_state = -1.0
        
        # Apply latch logic
        if self.latch_steps > 0:
            self.gripper_state = -1.0  # Keep closed
            self.latch_steps -= 1
            if self.latch_steps <= 0:
                self.latched = False
        
        out[6] = self.gripper_state
        
        return out
    
    def reset(self, **kwargs):
        """Reset with enhanced grasping state"""
        
        obs, info = super().reset(**kwargs)
        
        # Reset enhanced grasping state
        self.close_to_club = False
        self.gripper_closed_near_club = False
        self.grasp_attempts = 0
        self.last_grasp_attempt_step = 0
        
        return obs, info
    
    def get_info(self) -> Dict:
        """Get enhanced info including grasp attempts"""
        
        info = super().get_info()
        info.update({
            'grasp_attempts': self.grasp_attempts,
            'close_to_club': self.close_to_club,
            'gripper_closed_near_club': self.gripper_closed_near_club,
            'last_grasp_attempt_step': self.last_grasp_attempt_step,
        })
        return info
