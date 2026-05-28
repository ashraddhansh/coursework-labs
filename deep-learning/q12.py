import tensorflow as tf
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt

def build_policy_network(state_dim, action_dim):
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu', input_shape=(state_dim,)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(action_dim, activation='softmax')
    ])
    return model

def select_action(policy_network, state):
    state = np.expand_dims(state, axis=0)
    action_probs = policy_network(state, training=False).numpy()[0]
    action = np.random.choice(len(action_probs), p=action_probs)
    return action, np.log(action_probs[action])

def compute_returns(rewards, gamma):
    returns = []
    G = 0
    for reward in reversed(rewards):
        G = reward + gamma * G
        returns.insert(0, G)
    return np.array(returns)

def normalize_returns(returns):
    return (returns - np.mean(returns)) / (np.std(returns) + 1e-8)

def train_step(policy_network, optimizer, states, actions, returns):
    states = np.array(states)
    actions = np.array(actions)
    returns = np.array(returns)
    
    with tf.GradientTape() as tape:
        action_probs = policy_network(states, training=True)
        action_masks = tf.one_hot(actions, policy_network.output_shape[-1])
        selected_action_probs = tf.reduce_sum(action_probs * action_masks, axis=1)
        log_probs = tf.math.log(selected_action_probs + 1e-8)
        loss = -tf.reduce_mean(log_probs * returns)
    
    gradients = tape.gradient(loss, policy_network.trainable_variables)
    optimizer.apply_gradients(zip(gradients, policy_network.trainable_variables))
    
    return loss.numpy()

def moving_average(data, window=50):
    return np.convolve(data, np.ones(window)/window, mode='valid')

def train_policy_gradient():
    env = gym.make('CartPole-v1')
    
    state_dim = env.observation_space.shape[0]
    action_dim = int(env.action_space.n)
    learning_rate = 0.01
    gamma = 0.99
    num_episodes = 300
    
    policy_network = build_policy_network(state_dim, action_dim)
    optimizer = tf.keras.optimizers.Adam(learning_rate)
    
    print("Training Policy Gradient Agent on CartPole...\n")
    
    episode_rewards = []
    losses = []
    
    for episode in range(num_episodes):
        states, actions, rewards = [], [], []
        
        state, _ = env.reset()   # Gymnasium API
        
        done = False
        episode_reward = 0
        
        while not done:
            action, _ = select_action(policy_network, state)
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            
            episode_reward += reward
            state = next_state
        
        returns = compute_returns(rewards, gamma)
        returns = normalize_returns(returns)
        
        loss = train_step(policy_network, optimizer, states, actions, returns)
        
        episode_rewards.append(episode_reward)
        losses.append(loss)
        
        if episode % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            print(f"Episode {episode}, Reward: {episode_reward:.2f}, "
                  f"Avg Reward (last 50): {avg_reward:.2f}, Loss: {loss:.4f}")
        
        if len(episode_rewards) >= 100:
            if np.mean(episode_rewards[-100:]) >= 195:
                print(f"\nSolved at episode {episode}")
                break
    
    env.close()
    
    policy_network.save_weights("policy_gradient_cartpole.weights.h5")
    print("\nModel saved!")
    
    # ----------- PLOTS -----------
    plt.figure()
    plt.plot(episode_rewards, label="Episode Reward")
    
    if len(episode_rewards) >= 50:
        smoothed = moving_average(episode_rewards)
        plt.plot(range(len(smoothed)), smoothed, label="Smoothed Reward")
    
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Training Rewards")
    plt.legend()
    plt.grid()
    
    plt.figure()
    plt.plot(losses)
    plt.xlabel("Episode")
    plt.ylabel("Loss")
    plt.title("Policy Gradient Loss")
    plt.grid()
    
    plt.show()
    
    return policy_network, episode_rewards

def test_agent(policy_network, num_episodes=5):
    env = gym.make('CartPole-v1', render_mode='human')
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        
        done = False
        total_reward = 0
        
        while not done:
            action, _ = select_action(policy_network, state)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
        
        print(f"Test Episode {episode+1}: Reward = {total_reward}")
    
    env.close()

if __name__ == "__main__":
    policy_network, rewards = train_policy_gradient()
    # test_agent(policy_network)
