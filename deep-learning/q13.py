import tensorflow as tf
import numpy as np
import random
from collections import deque

# Global replay buffer
replay_buffer = deque(maxlen=10000)

def build_q_network(state_dim, action_dim):
    #Build Q-network model
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu', input_shape=(state_dim,)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(action_dim, activation='linear')
    ])
    return model

def add_to_buffer(state, action, reward, next_state, done):
    #Add transition to replay buffer
    replay_buffer.append((state, action, reward, next_state, done))

def sample_from_buffer(batch_size):
    #Sample random batch from replay buffer
    batch = random.sample(replay_buffer, batch_size)
    states, actions, rewards, next_states, dones = zip(*batch)
    
    return (
        np.array(states),
        np.array(actions),
        np.array(rewards, dtype=np.float32),
        np.array(next_states),
        np.array(dones, dtype=np.float32)
    )

def select_action(q_network, state, epsilon, action_dim):
    #Select action using epsilon-greedy policy
    if np.random.random() < epsilon:
        return np.random.randint(action_dim)
    
    state = np.expand_dims(state, axis=0)
    q_values = q_network(state, training=False)
    return np.argmax(q_values[0])

def train_step(q_network, target_network, optimizer, batch_size, gamma):
    #Perform one training step
    if len(replay_buffer) < batch_size:
        return 0.0
    
    # Sample batch
    states, actions, rewards, next_states, dones = sample_from_buffer(batch_size)
    
    # Calculate target Q-values
    next_q_values = target_network(next_states, training=False)
    max_next_q = np.max(next_q_values, axis=1)
    targets = rewards + (1 - dones) * gamma * max_next_q
    
    # Train network
    with tf.GradientTape() as tape:
        q_values = q_network(states, training=True)
        action_masks = tf.one_hot(actions, q_network.output_shape[-1])
        q_values_taken = tf.reduce_sum(q_values * action_masks, axis=1)
        loss = tf.reduce_mean(tf.square(targets - q_values_taken))
    
    gradients = tape.gradient(loss, q_network.trainable_variables)
    optimizer.apply_gradients(zip(gradients, q_network.trainable_variables))
    
    return loss.numpy()

def update_target_network(q_network, target_network):
    #Copy weights from Q-network to target network
    target_network.set_weights(q_network.get_weights())

def train_dqn():
    #Main training function
    # Hyperparameters
    state_dim = 4
    action_dim = 2
    learning_rate = 0.001
    gamma = 0.99
    epsilon = 1.0
    epsilon_decay = 0.995
    epsilon_min = 0.01
    batch_size = 64
    num_episodes = 500
    update_target_every = 10
    
    # Build networks
    q_network = build_q_network(state_dim, action_dim)
    target_network = build_q_network(state_dim, action_dim)
    update_target_network(q_network, target_network)
    
    # Optimizer
    optimizer = tf.keras.optimizers.Adam(learning_rate)
    
    print("Training DQN with Experience Replay...")
    
    for episode in range(num_episodes):
        # Initialize episode
        state = np.random.randn(state_dim)
        episode_reward = 0
        steps = 0
        done = False
        
        while not done and steps < 200:
            # Select and take action
            action = select_action(q_network, state, epsilon, action_dim)
            
            # Get next state (dummy for example)
            next_state = np.random.randn(state_dim)
            reward = np.random.randn()
            done = np.random.random() < 0.01
            
            # Store transition
            add_to_buffer(state, action, reward, next_state, done)
            
            # Train
            loss = train_step(q_network, target_network, optimizer, 
                            batch_size, gamma)
            
            episode_reward += reward
            state = next_state
            steps += 1
        
        # Update target network
        if episode % update_target_every == 0:
            update_target_network(q_network, target_network)
        
        # Decay epsilon
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
        
        # Print progress
        if episode % 50 == 0:
            print(f"Episode {episode}, Reward: {episode_reward:.2f}, "
                  f"Epsilon: {epsilon:.3f}, Buffer: {len(replay_buffer)}")
    
    print("Training completed!")
    q_network.save_weights("dqn.weights.h5")

# Run training
if __name__ == "__main__":
    train_dqn()
