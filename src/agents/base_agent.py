"""
Base agent class for Franka Golf RL
Defines the interface that all agents must implement
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

class BaseAgent(ABC):
    """Base class for all agents"""
    
    def __init__(self, action_space, observation_space, **kwargs):
        """
        Initialize the agent
        
        Args:
            action_space: Environment action space
            observation_space: Environment observation space
            **kwargs: Additional arguments
        """
        self.action_space = action_space
        self.observation_space = observation_space
        self.episode_count = 0
        self.step_count = 0
        
    @abstractmethod
    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """
        Choose an action based on the current observation
        
        Args:
            observation: Current environment observation
            deterministic: Whether to use deterministic policy
            
        Returns:
            Action to take
        """
        pass
    
    def reset(self):
        """Reset agent state between episodes"""
        self.episode_count += 1
        self.step_count = 0
    
    def step(self, observation: np.ndarray, reward: float, terminated: bool, truncated: bool, info: Dict[str, Any]):
        """
        Update agent with step information
        
        Args:
            observation: Current observation
            reward: Reward received
            terminated: Whether episode terminated
            truncated: Whether episode was truncated
            info: Additional information
        """
        self.step_count += 1
    
    def save(self, path: str):
        """Save agent to file"""
        raise NotImplementedError("Save method not implemented")
    
    def load(self, path: str):
        """Load agent from file"""
        raise NotImplementedError("Load method not implemented")
    
    def get_info(self) -> Dict[str, Any]:
        """Get agent information"""
        return {
            "episode_count": self.episode_count,
            "step_count": self.step_count,
            "agent_type": self.__class__.__name__
        }
