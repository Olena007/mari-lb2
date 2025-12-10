import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
from time import time
import pandas as pd
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ==================== БАЗОВИЙ КЛАС PSO ====================

class PSO:
    def __init__(self, objective_func, dim=30, n_particles=30, 
                 bounds=(-100, 100), w=0.7, c1=1.5, c2=1.5, 
                 max_iter=1000, v_max=None, w_scheme='const',
                 topology='gbest', topology_param=4,
                 boundary_method='reflection', seed=None):
        
        if seed is not None:
            np.random.seed(seed)
        
        self.objective_func = objective_func
        self.dim = dim
        self.n_particles = n_particles
        self.bounds = bounds
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.max_iter = max_iter
        self.v_max = v_max
        self.w_scheme = w_scheme
        self.topology = topology
        self.topology_param = topology_param
        self.boundary_method = boundary_method
        
        # Ініціалізація позицій та швидкостей
        self.positions = np.random.uniform(bounds[0], bounds[1], 
                                          (n_particles, dim))
        self.velocities = np.random.uniform(-1, 1, (n_particles, dim))
        
        # Обмеження початкової швидкості
        if v_max is not None:
            self.velocities = np.clip(self.velocities, -v_max, v_max)
        
        # Особисті найкращі позиції
        self.personal_best_pos = self.positions.copy()
        self.personal_best_val = np.array([objective_func(p) for p in self.positions])
        
        # Глобальні найкращі значення
        self.global_best_idx = np.argmin(self.personal_best_val)
        self.global_best_pos = self.personal_best_pos[self.global_best_idx].copy()
        self.global_best_val = self.personal_best_val[self.global_best_idx]
        
        # Локальні найкращі (для топологій)
        self.local_best_pos = self.personal_best_pos.copy()
        self.local_best_val = self.personal_best_val.copy()
        
        # Історія для аналізу
        self.history = {
            'global_best': [],
            'mean_fitness': [],
            'std_fitness': [],
            'positions': [],
            'velocities': [],
            'w_values': []
        }
        
        self.current_iter = 0
        self.start_time = None
        self.end_time = None
        
    def _update_w(self, iteration):
        """Оновлення коефіцієнта інерції згідно з обраною схемою"""
        if self.w_scheme == 'const':
            return self.w
        elif self.w_scheme == 'linear':
            w_start, w_end = (0.9, 0.4) if isinstance(self.w, float) else self.w
            return w_start - (w_start - w_end) * iteration / self.max_iter
        elif self.w_scheme == 'random':
            return np.random.uniform(0.4, 0.9)
        else:
            return self.w
    
    def _get_neighbors(self, particle_idx):
        """Отримання сусідів для частинки згідно з топологією"""
        if self.topology == 'gbest':
            # Всі частинки бачать глобальний мінімум
            return list(range(self.n_particles))
        elif self.topology == 'lbest' or self.topology == 'ring':
            # Кільцева топологія
            k = self.topology_param // 2
            neighbors = []
            for i in range(-k, k+1):
                neighbor_idx = (particle_idx + i) % self.n_particles
                neighbors.append(neighbor_idx)
            return neighbors
        elif self.topology == 'von_neumann':
            # 2D решітка (якщо n_particles - квадрат числа)
            side = int(np.sqrt(self.n_particles))
            if side * side == self.n_particles:
                row = particle_idx // side
                col = particle_idx % side
                neighbors = [
                    particle_idx,
                    (row * side + (col - 1) % side),  # ліво
                    (row * side + (col + 1) % side),  # право
                    (((row - 1) % side) * side + col),  # верх
                    (((row + 1) % side) * side + col)   # низ
                ]
                return list(set(neighbors))
            else:
                # Якщо не квадрат, повертаємо до ring
                k = self.topology_param // 2
                neighbors = []
                for i in range(-k, k+1):
                    neighbor_idx = (particle_idx + i) % self.n_particles
                    neighbors.append(neighbor_idx)
                return neighbors
        return list(range(self.n_particles))
    
    def _get_local_best(self, particle_idx):
        """Отримання локального найкращого для частинки"""
        neighbors = self._get_neighbors(particle_idx)
        neighbor_values = self.personal_best_val[neighbors]
        best_neighbor_idx = neighbors[np.argmin(neighbor_values)]
        return self.personal_best_pos[best_neighbor_idx].copy()
    
    def _handle_boundary(self, position, velocity):
        """Обробка виходу за межі пошуку"""
        if self.boundary_method == 'reflection':
            # Відбиття від меж
            for d in range(self.dim):
                if position[d] < self.bounds[0]:
                    position[d] = 2 * self.bounds[0] - position[d]
                    velocity[d] = -velocity[d] * 0.5
                elif position[d] > self.bounds[1]:
                    position[d] = 2 * self.bounds[1] - position[d]
                    velocity[d] = -velocity[d] * 0.5
                    
        elif self.boundary_method == 'clamp':
            # Відсікання до меж
            position = np.clip(position, self.bounds[0], self.bounds[1])
            
        elif self.boundary_method == 'periodic':
            # Періодичні умови (як кільце)
            for d in range(self.dim):
                if position[d] < self.bounds[0]:
                    position[d] = self.bounds[1] - (self.bounds[0] - position[d])
                elif position[d] > self.bounds[1]:
                    position[d] = self.bounds[0] + (position[d] - self.bounds[1])
                    
        elif self.boundary_method == 'resample':
            # Випадкова переініціалізація
            for d in range(self.dim):
                if position[d] < self.bounds[0] or position[d] > self.bounds[1]:
                    position[d] = np.random.uniform(self.bounds[0], self.bounds[1])
                    velocity[d] = np.random.uniform(-1, 1)
        
        return position, velocity
    
    def optimize(self, verbose=True, track_frequency=10):
        """Основна функція оптимізації"""
        self.start_time = time()
        
        for iteration in range(self.max_iter):
            self.current_iter = iteration
            
            # Оновлення коефіцієнта інерції
            current_w = self._update_w(iteration)
            self.history['w_values'].append(current_w)
            
            # Оновлення кожної частинки
            for i in range(self.n_particles):
                # Отримання локального найкращого
                if self.topology == 'gbest':
                    best_pos = self.global_best_pos
                else:
                    best_pos = self._get_local_best(i)
                
                # Генерація випадкових чисел
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                
                # Оновлення швидкості
                cognitive = self.c1 * r1 * (self.personal_best_pos[i] - self.positions[i])
                social = self.c2 * r2 * (best_pos - self.positions[i])
                self.velocities[i] = current_w * self.velocities[i] + cognitive + social
                
                # Обмеження швидкості
                if self.v_max is not None:
                    self.velocities[i] = np.clip(self.velocities[i], 
                                                -self.v_max, self.v_max)
                
                # Оновлення позиції
                self.positions[i] += self.velocities[i]
                
                # Обробка меж
                self.positions[i], self.velocities[i] = self._handle_boundary(
                    self.positions[i], self.velocities[i]
                )
                
                # Обчислення значення функції
                current_val = self.objective_func(self.positions[i])
                
                # Оновлення особистих найкращих значень
                if current_val < self.personal_best_val[i]:
                    self.personal_best_pos[i] = self.positions[i].copy()
                    self.personal_best_val[i] = current_val
                    
                    # Оновлення глобального найкращого
                    if current_val < self.global_best_val:
                        self.global_best_pos = self.positions[i].copy()
                        self.global_best_val = current_val
            
            # Збереження історії
            self.history['global_best'].append(self.global_best_val)
            
            current_fitness = np.array([self.objective_func(p) for p in self.positions])
            self.history['mean_fitness'].append(np.mean(current_fitness))
            self.history['std_fitness'].append(np.std(current_fitness))
            
            if iteration % track_frequency == 0:
                self.history['positions'].append(self.positions.copy())
                self.history['velocities'].append(self.velocities.copy())
            
            # Виведення прогресу
            if verbose and iteration % 100 == 0:
                print(f"Iтерація {iteration}: Найкраще = {self.global_best_val:.6e}, "
                      f"Mean = {np.mean(current_fitness):.2e}, "
                      f"w = {current_w:.3f}")
            
            # Критерій зупинки (необов'язково)
            if iteration > 100 and np.std(self.history['global_best'][-50:]) < 1e-10:
                if verbose:
                    print(f"Зупинка на ітерації {iteration} (стабілізація)")
                break
        
        self.end_time = time()
        
        if verbose:
            print(f"\nОптимізація завершена!")
            print(f"Час виконання: {self.end_time - self.start_time:.2f} сек")
            print(f"Фінальне найкраще значення: {self.global_best_val:.6e}")
            print(f"Знайдена позиція (перші 5 координат): {self.global_best_pos[:5]}")
        
        return self.global_best_pos, self.global_best_val, self.history

# ==================== ЦІЛЬОВІ ФУНКЦІЇ ====================

def sphere(x):
    """Функція сфери: f(x) = Σ x_i²"""
    return np.sum(x**2)

def rastrigin(x):
    """Функція Растрігіна"""
    d = len(x)
    return 10 * d + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

# ==================== ФУНКЦІЇ ДЛЯ ЕКСПЕРИМЕНТІВ ====================

def run_single_experiment(config, seed, verbose=False):
    """Запуск одного експерименту з заданою конфігурацією"""
    np.random.seed(seed)
    
    pso = PSO(
        objective_func=sphere,
        dim=config['dim'],
        n_particles=config['n_particles'],
        bounds=config['bounds'],
        w=config['w'],
        c1=config['c1'],
        c2=config['c2'],
        max_iter=config['max_iter'],
        v_max=config.get('v_max'),
        w_scheme=config.get('w_scheme', 'const'),
        topology=config.get('topology', 'gbest'),
        boundary_method=config.get('boundary_method', 'reflection'),
        seed=seed
    )
    
    best_pos, best_val, history = pso.optimize(verbose=verbose)
    
    return {
        'seed': seed,
        'best_value': best_val,
        'best_position': best_pos,
        'history': history,
        'config': config,
        'time': pso.end_time - pso.start_time,
        'final_iter': pso.current_iter
    }

def run_multiple_experiments(config, seeds, verbose=False):
    """Запуск серії експериментів з різними seeds"""
    results = []
    
    for i, seed in enumerate(seeds):
        if verbose:
            print(f"\nЗапуск експерименту {i+1}/{len(seeds)} з seed={seed}")
        
        result = run_single_experiment(config, seed, verbose=False)
        results.append(result)
        
        if verbose:
            print(f"  Найкраще значення: {result['best_value']:.6e}")
            print(f"  Час виконання: {result['time']:.2f} сек")
    
    return results

def compare_w_schemes(dim=30, n_particles=30, max_iter=500, seeds=None):
    """Порівняння різних схем оновлення коефіцієнта інерції"""
    if seeds is None:
        seeds = list(range(10))
    
    schemes = {
        'const_07': {'w': 0.7, 'w_scheme': 'const'},
        'const_09': {'w': 0.9, 'w_scheme': 'const'},
        'linear_09_04': {'w': (0.9, 0.4), 'w_scheme': 'linear'},
        'random_04_09': {'w': (0.4, 0.9), 'w_scheme': 'random'}
    }
    
    all_results = {}
    
    for scheme_name, w_config in schemes.items():
        print(f"\n{'='*50}")
        print(f"Тестування схеми: {scheme_name}")
        print('='*50)
        
        config = {
            'dim': dim,
            'n_particles': n_particles,
            'bounds': (-100, 100),
            'w': w_config['w'],
            'c1': 1.5,
            'c2': 1.5,
            'max_iter': max_iter,
            'v_max': 20,  # 0.2 * (100 - (-100))
            'w_scheme': w_config['w_scheme']
        }
        
        results = run_multiple_experiments(config, seeds, verbose=True)
        all_results[scheme_name] = results
    
    return all_results

def compare_vmax_settings(dim=30, n_particles=30, max_iter=500, seeds=None):
    """Порівняння різних обмежень швидкості"""
    if seeds is None:
        seeds = list(range(10))
    
    vmax_settings = {
        'no_limit': None,
        'vmax_01': 20,  # 0.1 * range
        'vmax_02': 40,  # 0.2 * range
        'vmax_05': 100  # 0.5 * range
    }
    
    all_results = {}
    
    for vmax_name, vmax_value in vmax_settings.items():
        print(f"\n{'='*50}")
        print(f"Тестування обмеження швидкості: {vmax_name}")
        print('='*50)
        
        config = {
            'dim': dim,
            'n_particles': n_particles,
            'bounds': (-100, 100),
            'w': 0.7,
            'c1': 1.5,
            'c2': 1.5,
            'max_iter': max_iter,
            'v_max': vmax_value,
            'w_scheme': 'const'
        }
        
        results = run_multiple_experiments(config, seeds, verbose=True)
        all_results[vmax_name] = results
    
    return all_results

def compare_boundary_methods(dim=30, n_particles=30, max_iter=500, seeds=None):
    """Порівняння методів обробки меж"""
    if seeds is None:
        seeds = list(range(5))  # Менше seeds для швидкості
    
    methods = {
        'reflection': 'reflection',
        'clamp': 'clamp', 
        'periodic': 'periodic',
        'resample': 'resample'
    }
    
    all_results = {}
    
    for method_name, method_value in methods.items():
        print(f"\n{'='*50}")
        print(f"Тестування методу обробки меж: {method_name}")
        print('='*50)
        
        config = {
            'dim': dim,
            'n_particles': n_particles,
            'bounds': (-100, 100),
            'w': (0.9, 0.4),  # Найкраща схема з попередніх експериментів
            'c1': 1.5,
            'c2': 1.5,
            'max_iter': max_iter,
            'v_max': 40,
            'w_scheme': 'linear',
            'boundary_method': method_value
        }
        
        results = []
        for i, seed in enumerate(seeds):
            if i < 3:  # Тільки перші 3 для детального виводу
                result = run_single_experiment(config, seed, verbose=False)
            else:
                result = run_single_experiment(config, seed, verbose=False)
            results.append(result)
            
            if i < 3:
                print(f"  Seed {seed}: Найкраще = {result['best_value']:.6e}")
        
        all_results[method_name] = results
    
    return all_results

def compare_topologies(dim=30, n_particles=30, max_iter=500, seeds=None):
    """Порівняння різних топологій рою"""
    if seeds is None:
        seeds = list(range(5))
    
    topologies = {
        'gbest': {'topology': 'gbest', 'topology_param': 4},
        'ring_4': {'topology': 'ring', 'topology_param': 4},
        'ring_8': {'topology': 'ring', 'topology_param': 8},
    }
    
    all_results = {}
    
    for topology_name, top_config in topologies.items():
        print(f"\n{'='*50}")
        print(f"Тестування топології: {topology_name}")
        print('='*50)
        
        config = {
            'dim': dim,
            'n_particles': n_particles,
            'bounds': (-100, 100),
            'w': (0.9, 0.4),
            'c1': 1.5,
            'c2': 1.5,
            'max_iter': max_iter,
            'v_max': 40,
            'w_scheme': 'linear',
            'topology': top_config['topology'],
            'topology_param': top_config['topology_param'],
            'boundary_method': 'reflection'
        }
        
        results = []
        for i, seed in enumerate(seeds):
            result = run_single_experiment(config, seed, verbose=False)
            results.append(result)
            
            if i < 3:
                print(f"  Seed {seed}: Найкраще = {result['best_value']:.6e}")
        
        all_results[topology_name] = results
    
    return all_results

def compare_stopping_criteria(dim=30, n_particles=30, seeds=None):
    """Порівняння різних критеріїв зупинки"""
    if seeds is None:
        seeds = list(range(5))
    
    class PSOWithStopping(PSO):
        """Розширений PSO з різними критеріями зупинки"""
        
        def optimize_with_criteria(self, criterion='fixed', 
                                 target_value=1e-10, 
                                 patience=50,
                                 verbose=True):
            """Оптимізація з різними критеріями зупинки"""
            self.start_time = time()
            no_improvement_count = 0
            previous_best = float('inf')
            
            for iteration in range(self.max_iter):
                self.current_iter = iteration
                
                current_w = self._update_w(iteration)
                self.history['w_values'].append(current_w)
                
                for i in range(self.n_particles):
                    if self.topology == 'gbest':
                        best_pos = self.global_best_pos
                    else:
                        best_pos = self._get_local_best(i)
                    
                    r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                    
                    cognitive = self.c1 * r1 * (self.personal_best_pos[i] - self.positions[i])
                    social = self.c2 * r2 * (best_pos - self.positions[i])
                    self.velocities[i] = current_w * self.velocities[i] + cognitive + social
                    
                    if self.v_max is not None:
                        self.velocities[i] = np.clip(self.velocities[i], 
                                                    -self.v_max, self.v_max)
                    
                    self.positions[i] += self.velocities[i]
                    
                    self.positions[i], self.velocities[i] = self._handle_boundary(
                        self.positions[i], self.velocities[i]
                    )
                    
                    current_val = self.objective_func(self.positions[i])
                    
                    if current_val < self.personal_best_val[i]:
                        self.personal_best_pos[i] = self.positions[i].copy()
                        self.personal_best_val[i] = current_val
                        
                        if current_val < self.global_best_val:
                            self.global_best_pos = self.positions[i].copy()
                            self.global_best_val = current_val
                
                self.history['global_best'].append(self.global_best_val)
                
                current_fitness = np.array([self.objective_func(p) for p in self.positions])
                self.history['mean_fitness'].append(np.mean(current_fitness))
                self.history['std_fitness'].append(np.std(current_fitness))
                
                if iteration % 10 == 0:
                    self.history['positions'].append(self.positions.copy())
                    self.history['velocities'].append(self.velocities.copy())
                
                # Перевірка критеріїв зупинки
                if criterion == 'fixed':
                    # Фіксована кількість ітерацій - нічого не робимо
                    pass
                    
                elif criterion == 'value_threshold':
                    # Зупинка при досягненні цільового значення
                    if self.global_best_val <= target_value:
                        if verbose:
                            print(f"Зупинка на ітерації {iteration}: досягнуто значення {target_value}")
                        break
                
                elif criterion == 'no_improvement':
                    # Зупинка при відсутності поліпшення
                    if abs(self.global_best_val - previous_best) < 1e-12:
                        no_improvement_count += 1
                    else:
                        no_improvement_count = 0
                        previous_best = self.global_best_val
                    
                    if no_improvement_count >= patience:
                        if verbose:
                            print(f"Зупинка на ітерації {iteration}: немає поліпшень протягом {patience} ітерацій")
                        break
                
                elif criterion == 'stagnation':
                    # Зупинка при стагнації (мала зміна best value)
                    if iteration > 100:
                        recent_vals = self.history['global_best'][-50:]
                        if np.std(recent_vals) < 1e-10:
                            if verbose:
                                print(f"Зупинка на ітерації {iteration}: стагнація")
                            break
            
            self.end_time = time()
            
            if verbose:
                print(f"\nОптимізація завершена!")
                print(f"Фінальне найкраще значення: {self.global_best_val:.6e}")
                print(f"Використано ітерацій: {iteration + 1}")
                print(f"Час виконання: {self.end_time - self.start_time:.2f} сек")
            
            return self.global_best_pos, self.global_best_val, self.history
    
    criteria = {
        'fixed_500': {'criterion': 'fixed', 'max_iter': 500},
        'value_1e-10': {'criterion': 'value_threshold', 'max_iter': 1000, 'target': 1e-10},
        'no_improve_50': {'criterion': 'no_improvement', 'max_iter': 1000, 'patience': 50},
        'stagnation': {'criterion': 'stagnation', 'max_iter': 1000}
    }
    
    all_results = {}
    
    for criterion_name, crit_config in criteria.items():
        print(f"\n{'='*50}")
        print(f"Тестування критерію зупинки: {criterion_name}")
        print('='*50)
        
        results = []
        for i, seed in enumerate(seeds):
            np.random.seed(seed)
            
            pso = PSOWithStopping(
                objective_func=sphere,
                dim=dim,
                n_particles=n_particles,
                bounds=(-100, 100),
                w=(0.9, 0.4),
                c1=1.5,
                c2=1.5,
                max_iter=crit_config['max_iter'],
                v_max=40,
                w_scheme='linear',
                topology='gbest',
                boundary_method='reflection',
                seed=seed
            )
            
            if criterion_name == 'fixed_500':
                best_pos, best_val, history = pso.optimize_with_criteria(
                    criterion='fixed', verbose=False
                )
            elif criterion_name == 'value_1e-10':
                best_pos, best_val, history = pso.optimize_with_criteria(
                    criterion='value_threshold', 
                    target_value=crit_config['target'],
                    verbose=False
                )
            elif criterion_name == 'no_improve_50':
                best_pos, best_val, history = pso.optimize_with_criteria(
                    criterion='no_improvement',
                    patience=crit_config['patience'],
                    verbose=False
                )
            elif criterion_name == 'stagnation':
                best_pos, best_val, history = pso.optimize_with_criteria(
                    criterion='stagnation',
                    verbose=False
                )
            
            results.append({
                'seed': seed,
                'best_value': best_val,
                'history': history,
                'iterations': pso.current_iter + 1,
                'time': pso.end_time - pso.start_time
            })
            
            if i < 3:
                print(f"  Seed {seed}: Найкраще = {best_val:.6e}, "
                      f"Ітерацій = {pso.current_iter + 1}, "
                      f"Час = {pso.end_time - pso.start_time:.2f}с")
        
        all_results[criterion_name] = results
    
    return all_results

def plot_comparison_table(results_dict, title="Порівняння результатів"):
    """Створення таблиці для порівняння різних методів"""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('tight')
    ax.axis('off')
    
    # Підготовка даних для таблиці
    table_data = []
    headers = ['Метод', 'Найкраще', 'Найгірше', 'Середнє ± STD', 
               'Успішність (<1e-8)', 'Ітерації', 'Час (с)']
    
    for method_name, results_list in results_dict.items():
        best_values = [r['best_value'] for r in results_list]
        times = [r['time'] for r in results_list]
        
        # Отримання кількості ітерацій (якщо є)
        if 'iterations' in results_list[0]:
            iterations = [r['iterations'] for r in results_list]
            avg_iter = f"{np.mean(iterations):.0f} ± {np.std(iterations):.0f}"
        else:
            avg_iter = "500"
        
        success_rate = np.sum(np.array(best_values) < 1e-8) / len(best_values) * 100
        
        row = [
            method_name,
            f"{np.min(best_values):.2e}",
            f"{np.max(best_values):.2e}",
            f"{np.mean(best_values):.2e} ± {np.std(best_values):.2e}",
            f"{success_rate:.1f}%",
            avg_iter,
            f"{np.mean(times):.2f} ± {np.std(times):.2f}"
        ]
        table_data.append(row)
    
    # Створення таблиці
    table = ax.table(cellText=table_data, colLabels=headers, 
                     cellLoc='center', loc='center',
                     colColours=['#f2f2f2']*len(headers))
    
    # Форматування таблиці
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Задання кольорів для комірок
    for i in range(len(table_data) + 1):
        for j in range(len(headers)):
            cell = table[(i, j)]
            if i == 0:
                cell.set_text_props(weight='bold', color='white')
                cell.set_facecolor('#4CAF50')
            else:
                if j == 4:  # Стовпець успішності
                    success = float(table_data[i-1][j].replace('%', ''))
                    if success > 80:
                        cell.set_facecolor('#C8E6C9')  # зелений
                    elif success > 50:
                        cell.set_facecolor('#FFF9C4')  # жовтий
                    else:
                        cell.set_facecolor('#FFCDD2')  # червоний
    
    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.show()

# ==================== ВІЗУАЛІЗАЦІЯ ====================

def plot_convergence_comparison(results_dict, title="Порівняння збіжності", save_path=None):
    """Побудова графіків збіжності для різних схем"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(results_dict)))
    
    for idx, (scheme_name, results_list) in enumerate(results_dict.items()):
        ax = axes[idx]
        
        # Середня збіжність
        histories = [r['history']['global_best'] for r in results_list]
        min_len = min(len(h) for h in histories)
        truncated_histories = [h[:min_len] for h in histories]
        
        mean_history = np.mean(truncated_histories, axis=0)
        std_history = np.std(truncated_histories, axis=0)
        
        iterations = range(min_len)
        
        ax.semilogy(iterations, mean_history, label='Середнє', color=colors[idx], linewidth=2)
        ax.fill_between(iterations, 
                       mean_history - std_history, 
                       mean_history + std_history, 
                       alpha=0.2, color=colors[idx])
        
        # Додавання останніх значень
        final_values = [r['best_value'] for r in results_list]
        ax.axhline(y=np.mean(final_values), color=colors[idx], linestyle='--', alpha=0.5)
        
        ax.set_title(f"{scheme_name}", fontsize=12, fontweight='bold')
        ax.set_xlabel("Ітерація")
        ax.set_ylabel("Найкраще значення (log)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Додавання статистики
        stats_text = (f"Mean = {np.mean(final_values):.2e}\n"
                     f"Std = {np.std(final_values):.2e}\n"
                     f"Min = {np.min(final_values):.2e}\n"
                     f"Time = {np.mean([r['time'] for r in results_list]):.2f}s")
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                verticalalignment='top', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_particle_trajectories_2d(results, save_path=None):
    """Візуалізація траєкторій частинок у 2D просторі"""
    fig = plt.figure(figsize=(15, 5))
    
    # Вибір перших двох вимірів для візуалізації
    positions_history = results['history']['positions']
    
    # Графік 1: Траєкторії всіх частинок
    ax1 = plt.subplot(131)
    
    for particle_idx in range(min(10, len(positions_history[0]))):  # Перші 10 частинок
        x_traj = [pos[particle_idx, 0] for pos in positions_history]
        y_traj = [pos[particle_idx, 1] for pos in positions_history]
        
        ax1.plot(x_traj, y_traj, alpha=0.5, linewidth=0.5)
        ax1.scatter(x_traj[0], y_traj[0], s=50, marker='o', edgecolors='black')
        ax1.scatter(x_traj[-1], y_traj[-1], s=100, marker='*', color='red', edgecolors='black')
    
    ax1.scatter(0, 0, s=200, marker='X', color='gold', edgecolors='black', 
               label='Глобальний мінімум')
    ax1.set_xlim(-100, 100)
    ax1.set_ylim(-100, 100)
    ax1.set_xlabel("x₁")
    ax1.set_ylabel("x₂")
    ax1.set_title("Траєкторії частинок у 2D")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Графік 2: Теплова карта густини частинок
    ax2 = plt.subplot(132)
    
    # Збираємо всі позиції
    all_x = []
    all_y = []
    for pos in positions_history:
        all_x.extend(pos[:, 0])
        all_y.extend(pos[:, 1])
    
    heatmap, xedges, yedges = np.histogram2d(all_x, all_y, bins=50, 
                                            range=[[-100, 100], [-100, 100]])
    
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
    im = ax2.imshow(heatmap.T, extent=extent, origin='lower', 
                   cmap='hot', aspect='auto')
    ax2.scatter(0, 0, s=200, marker='X', color='cyan', edgecolors='black')
    ax2.set_xlabel("x₁")
    ax2.set_ylabel("x₂")
    ax2.set_title("Теплова карта густини частинок")
    plt.colorbar(im, ax=ax2, label='Кількість частинок')
    
    # Графік 3: Швидкості частинок
    ax3 = plt.subplot(133)
    
    velocities_history = results['history']['velocities']
    avg_speeds = []
    max_speeds = []
    
    for vel in velocities_history:
        speeds = np.sqrt(np.sum(vel**2, axis=1))
        avg_speeds.append(np.mean(speeds))
        max_speeds.append(np.max(speeds))
    
    iterations = range(len(velocities_history))
    ax3.plot(iterations, avg_speeds, label='Середня швидкість', linewidth=2)
    ax3.plot(iterations, max_speeds, label='Максимальна швидкість', linewidth=2)
    ax3.set_xlabel("Ітерація (кожні 10)")
    ax3.set_ylabel("Швидкість")
    ax3.set_title("Динаміка швидкостей частинок")
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    plt.suptitle(f"Аналіз руху частинок (Seed: {results['seed']})", 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def animate_particles_2d(results, save_path=None):
    """Анімація руху частинок у 2D просторі"""
    positions_history = results['history']['positions']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Налаштування першого графіка (позиції)
    ax1.set_xlim(-100, 100)
    ax1.set_ylim(-100, 100)
    ax1.set_xlabel("x₁")
    ax1.set_ylabel("x₂")
    ax1.set_title("Рух частинок у просторі")
    ax1.grid(True, alpha=0.3)
    ax1.scatter(0, 0, s=200, marker='X', color='gold', edgecolors='black', 
               label='Мінімум')
    
    # Налаштування другого графіка (значення функції)
    ax2.set_xlim(0, len(positions_history))
    ax2.set_ylim(1e-10, 1e6)
    ax2.set_yscale('log')
    ax2.set_xlabel("Ітерація")
    ax2.set_ylabel("Найкраще значення")
    ax2.set_title("Збіжність")
    ax2.grid(True, alpha=0.3)
    
    # Ініціалізація об'єктів для анімації
    scatter = ax1.scatter([], [], s=30, alpha=0.6, c='blue')
    best_point = ax1.scatter([], [], s=100, marker='*', color='red', edgecolors='black')
    line, = ax2.plot([], [], 'r-', linewidth=2, label='Найкраще значення')
    current_best_text = ax2.text(0.02, 0.98, '', transform=ax2.transAxes,
                                verticalalignment='top')
    
    convergence_history = results['history']['global_best']
    
    def init():
        scatter.set_offsets(np.empty((0, 2)))
        best_point.set_offsets(np.empty((0, 2)))
        line.set_data([], [])
        current_best_text.set_text('')
        return scatter, best_point, line, current_best_text
    
    def animate(i):
        # Оновлення позицій частинок
        current_pos = positions_history[i]
        scatter.set_offsets(current_pos[:, :2])
        
        # Знаходження найкращої частинки
        current_values = np.array([sphere(pos) for pos in current_pos])
        best_idx = np.argmin(current_values)
        best_pos = current_pos[best_idx, :2]
        best_point.set_offsets([best_pos])
        
        # Оновлення графіка збіжності
        x_data = range(i+1)
        y_data = convergence_history[:i+1]
        line.set_data(x_data, y_data)
        
        # Оновлення тексту
        current_best_text.set_text(f"Ітерація: {i*10}\n"
                                  f"Найкраще: {convergence_history[i]:.2e}")
        
        # Автомасштабування другого графіка
        if len(y_data) > 0:
            ax2.set_xlim(0, max(10, len(x_data)*1.1))
            ax2.set_ylim(max(1e-10, np.min(y_data)*0.1), 
                        max(1e-10, np.max(y_data)*10))
        
        return scatter, best_point, line, current_best_text
    
    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                  frames=len(positions_history),
                                  interval=100, blit=True)
    
    plt.tight_layout()
    
    if save_path:
        anim.save(save_path, writer='pillow', fps=10, dpi=100)
    
    plt.show()
    return anim

def plot_statistical_analysis(all_results, save_path=None):
    """Статистичний аналіз результатів"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Підготовка даних
    data_for_plot = []
    labels = []
    
    for scheme_name, results_list in all_results.items():
        final_values = [r['best_value'] for r in results_list]
        times = [r['time'] for r in results_list]
        data_for_plot.append(final_values)
        labels.append(scheme_name)
    
    # 1. Boxplot фінальних значень
    ax1 = axes[0, 0]
    bp = ax1.boxplot(data_for_plot, labels=labels, patch_artist=True)
    
    # Кольори для boxplot
    colors = plt.cm.Set2(np.linspace(0, 1, len(labels)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    ax1.set_yscale('log')
    ax1.set_ylabel('Фінальне значення (log)')
    ax1.set_title('Розподіл фінальних значень')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. Середні значення з довірчими інтервалами
    ax2 = axes[0, 1]
    means = [np.mean(vals) for vals in data_for_plot]
    stds = [np.std(vals) for vals in data_for_plot]
    conf_intervals = [1.96 * std / np.sqrt(len(vals)) for std, vals in zip(stds, data_for_plot)]
    
    x_pos = np.arange(len(labels))
    bars = ax2.bar(x_pos, means, yerr=conf_intervals, 
                  capsize=5, color=colors, alpha=0.7)
    ax2.set_yscale('log')
    ax2.set_ylabel('Середнє значення (log)')
    ax2.set_title('Середні значення з 95% довірчим інтервалом')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, rotation=45)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Час виконання
    ax3 = axes[0, 2]
    times_data = []
    for scheme_name, results_list in all_results.items():
        times = [r['time'] for r in results_list]
        times_data.append(times)
    
    bp_time = ax3.boxplot(times_data, labels=labels, patch_artist=True)
    for patch, color in zip(bp_time['boxes'], colors):
        patch.set_facecolor(color)
    
    ax3.set_ylabel('Час виконання (сек)')
    ax3.set_title('Розподіл часу виконання')
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.tick_params(axis='x', rotation=45)
    
    # 4. Кореляція між часом та якістю
    ax4 = axes[1, 0]
    for idx, (scheme_name, results_list) in enumerate(all_results.items()):
        times = [r['time'] for r in results_list]
        values = [r['best_value'] for r in results_list]
        ax4.scatter(times, values, color=colors[idx], 
                   label=scheme_name, alpha=0.6, s=50)
    
    ax4.set_xlabel('Час виконання (сек)')
    ax4.set_ylabel('Найкраще значення')
    ax4.set_yscale('log')
    ax4.set_title('Кореляція: час vs якість')
    ax4.grid(True, alpha=0.3)
    ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # 5. Швидкість збіжності (ітерації до певної точності)
    ax5 = axes[1, 1]
    
    for idx, (scheme_name, results_list) in enumerate(all_results.items()):
        iterations_to_target = []
        for result in results_list:
            history = result['history']['global_best']
            # Знаходимо першу ітерацію, де досягнуто 1e-10
            target = 1e-10
            for i, val in enumerate(history):
                if val <= target:
                    iterations_to_target.append(i)
                    break
            else:
                iterations_to_target.append(len(history))
        
        ax5.scatter([idx]*len(iterations_to_target), iterations_to_target, 
                   color=colors[idx], alpha=0.6, s=50)
        ax5.errorbar(idx, np.mean(iterations_to_target), 
                    yerr=np.std(iterations_to_target),
                    color='black', capsize=5, marker='o', markersize=8)
    
    ax5.set_xlabel('Схема')
    ax5.set_ylabel('Ітерації до 1e-10')
    ax5.set_title('Швидкість збіжності')
    ax5.set_xticks(range(len(labels)))
    ax5.set_xticklabels(labels, rotation=45)
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. Heatmap успішності
    ax6 = axes[1, 2]
    
    success_rates = []
    for vals in data_for_plot:
        # Вважаємо успіхом значення < 1e-8
        success_rate = np.sum(np.array(vals) < 1e-8) / len(vals) * 100
        success_rates.append(success_rate)
    
    im = ax6.imshow(np.array(success_rates).reshape(1, -1), 
                   cmap='RdYlGn', aspect='auto', 
                   vmin=0, vmax=100)
    
    ax6.set_xticks(range(len(labels)))
    ax6.set_xticklabels(labels, rotation=45)
    ax6.set_yticks([])
    ax6.set_title('Успішність (%)')
    
    # Додавання значень у комірки
    for i, rate in enumerate(success_rates):
        ax6.text(i, 0, f'{rate:.1f}%', ha='center', va='center', 
                color='black', fontweight='bold')
    
    plt.colorbar(im, ax=ax6, label='Успішність (%)')
    
    plt.suptitle('Статистичний аналіз різних схем PSO', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def print_results_summary(all_results):
    """Виведення зведеної статистики"""
    print("="*80)
    print("РЕЗУЛЬТАТИ ЕКСПЕРИМЕНТІВ".center(80))
    print("="*80)
    
    for scheme_name, results_list in all_results.items():
        print(f"\n{'='*60}")
        print(f"СХЕМА: {scheme_name}")
        print('='*60)
        
        best_values = [r['best_value'] for r in results_list]
        times = [r['time'] for r in results_list]
        iterations = [r['final_iter'] for r in results_list]
        
        print(f"Кількість запусків: {len(results_list)}")
        print(f"Найкраще значення: {np.min(best_values):.6e}")
        print(f"Найгірше значення: {np.max(best_values):.6e}")
        print(f"Середнє значення: {np.mean(best_values):.6e} ± {np.std(best_values):.6e}")
        print(f"Медіана: {np.median(best_values):.6e}")
        print(f"Успішність (<1e-8): {np.sum(np.array(best_values) < 1e-8)}/{len(best_values)}")
        print(f"Середній час: {np.mean(times):.2f} ± {np.std(times):.2f} сек")
        print(f"Середні ітерації: {np.mean(iterations):.0f} ± {np.std(iterations):.0f}")

# ==================== ОСНОВНА ЧАСТИНА ====================

# def main():
#     """Основна функція для запуску всіх експериментів"""
    
#     print("\n" + "="*80)
#     print("ЛАБОРАТОРНА РОБОТА №2: АЛГОРИТМ PSO".center(80))
#     print("="*80 + "\n")
    
#     # Налаштування
#     seeds = list(range(10))  # 10 різних seed для статистики
#     dim = 30
#     n_particles = 30
#     max_iter = 500
    
#     # Експеримент 1: Порівняння схем інерції
#     print("\n" + "="*80)
#     print("ЕКСПЕРИМЕНТ 1: Порівняння схем оновлення коефіцієнта інерції ω".center(80))
#     print("="*80)
    
#     results_w_schemes = compare_w_schemes(dim, n_particles, max_iter, seeds)
    
#     # Візуалізація результатів
#     plot_convergence_comparison(
#         results_w_schemes,
#         title="Порівняння збіжності для різних схем ω",
#         save_path="pso_w_schemes_comparison.png"
#     )
    
#     plot_statistical_analysis(
#         results_w_schemes,
#         save_path="pso_statistical_analysis.png"
#     )
    
#     # Експеримент 2: Порівняння обмежень швидкості
#     print("\n" + "="*80)
#     print("ЕКСПЕРИМЕНТ 2: Порівняння обмежень максимальної швидкості v_max".center(80))
#     print("="*80)
    
#     results_vmax = compare_vmax_settings(dim, n_particles, max_iter, seeds)
    
#     # Візуалізація
#     plot_convergence_comparison(
#         results_vmax,
#         title="Порівняння збіжності для різних v_max",
#         save_path="pso_vmax_comparison.png"
#     )
    
#     # Експеримент 3: Детальний аналіз однієї конфігурації
#     print("\n" + "="*80)
#     print("ЕКСПЕРИМЕНТ 3: Детальний аналіз однієї конфігурації".center(80))
#     print("="*80)
    
#     config_best = {
#         'dim': 30,
#         'n_particles': 30,
#         'bounds': (-100, 100),
#         'w': (0.9, 0.4),
#         'c1': 1.5,
#         'c2': 1.5,
#         'max_iter': 500,
#         'v_max': 40,
#         'w_scheme': 'linear',
#         'topology': 'gbest',
#         'boundary_method': 'reflection'
#     }
    
#     # Запуск з детальним логуванням
#     print("\nЗапуск PSO з наступними параметрами:")
#     for key, value in config_best.items():
#         print(f"  {key}: {value}")
    
#     result_detailed = run_single_experiment(config_best, seed=42, verbose=True)
    
#     # Візуалізація траєкторій
#     plot_particle_trajectories_2d(
#         result_detailed,
#         save_path="pso_particle_trajectories.png"
#     )
    
#     # Анімація (може бути повільною, можна закоментувати для швидкого запуску)
#     print("\nСтворення анімації...")
#     anim = animate_particles_2d(
#         result_detailed,
#         save_path="pso_animation.gif"
#     )
    
#     # Виведення зведеної статистики
#     print("\n" + "="*80)
#     print("ЗВЕДЕНА СТАТИСТИКА".center(80))
#     print("="*80)
    
#     print_results_summary(results_w_schemes)
    
#     print("\n" + "="*80)

def main():
    """Основна функція для запуску всіх експериментів"""
    
    print("\n" + "="*80)
    print("ЛАБОРАТОРНА РОБОТА №2: АЛГОРИТМ PSO".center(80))
    print("="*80 + "\n")
    
    # Налаштування
    seeds = list(range(10))  # 10 різних seed для статистики
    dim = 30
    n_particles = 30
    max_iter = 500
    
    # Експеримент 1: Порівняння схем інерції (ОБОВ'ЯЗКОВО для варіанту 1)
    print("\n" + "="*80)
    print("ЕКСПЕРИМЕНТ 1: Порівняння схем оновлення коефіцієнта інерції ω".center(80))
    print("="*80)
    
    # Тільки 3 схеми згідно з варіантом
    schemes_selected = {
        'const_07': {'w': 0.7, 'w_scheme': 'const'},
        'linear_09_04': {'w': (0.9, 0.4), 'w_scheme': 'linear'},
        'random_04_09': {'w': (0.4, 0.9), 'w_scheme': 'random'}
    }
    
    results_w_schemes = {}
    for scheme_name, w_config in schemes_selected.items():
        print(f"\n{'='*50}")
        print(f"Тестування схеми: {scheme_name}")
        print('='*50)
        
        config = {
            'dim': dim,
            'n_particles': n_particles,
            'bounds': (-100, 100),
            'w': w_config['w'],
            'c1': 1.5,
            'c2': 1.5,
            'max_iter': max_iter,
            'v_max': 20,
            'w_scheme': w_config['w_scheme']
        }
        
        results = run_multiple_experiments(config, seeds, verbose=True)
        results_w_schemes[scheme_name] = results
    
    # Візуалізація результатів
    plot_convergence_comparison(
        results_w_schemes,
        title="Порівняння збіжності для різних схем ω",
        save_path="pso_w_schemes_comparison.png"
    )
    
    plot_statistical_analysis(
        results_w_schemes,
        save_path="pso_statistical_analysis.png"
    )
    
    # Таблиця порівняння
    plot_comparison_table(results_w_schemes, "Порівняння схем інерції ω")
    
    # Експеримент 2: Порівняння обмежень швидкості
    print("\n" + "="*80)
    print("ЕКСПЕРИМЕНТ 2: Порівняння обмежень максимальної швидкості v_max".center(80))
    print("="*80)
    
    results_vmax = compare_vmax_settings(dim, n_particles, max_iter, seeds)
    
    # Візуалізація
    plot_convergence_comparison(
        results_vmax,
        title="Порівняння збіжності для різних v_max",
        save_path="pso_vmax_comparison.png"
    )
    
    # Таблиця порівняння
    plot_comparison_table(results_vmax, "Порівняння обмежень швидкості v_max")
    
    # Експеримент 3: Порівняння методів обробки меж
    print("\n" + "="*80)
    print("ЕКСПЕРИМЕНТ 3: Порівняння методів обробки меж".center(80))
    print("="*80)
    
    results_boundary = compare_boundary_methods(dim, n_particles, max_iter, seeds[:5])
    
    plot_convergence_comparison(
        results_boundary,
        title="Порівняння методів обробки меж",
        save_path="pso_boundary_comparison.png"
    )
    
    plot_comparison_table(results_boundary, "Порівняння методів обробки меж")
    
    # Експеримент 4: Порівняння топологій
    print("\n" + "="*80)
    print("ЕКСПЕРИМЕНТ 4: Порівняння топологій рою".center(80))
    print("="*80)
    
    results_topology = compare_topologies(dim, n_particles, max_iter, seeds[:5])
    
    plot_convergence_comparison(
        results_topology,
        title="Порівняння топологій рою",
        save_path="pso_topology_comparison.png"
    )
    
    plot_comparison_table(results_topology, "Порівняння топологій рою")
    
    # Експеримент 5: Порівняння критеріїв зупинки
    print("\n" + "="*80)
    print("ЕКСПЕРИМЕНТ 5: Порівняння критеріїв зупинки".center(80))
    print("="*80)
    
    results_stopping = compare_stopping_criteria(dim, n_particles, seeds[:5])
    
    # Спеціальна візуалізація для критеріїв зупинки
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, (criterion_name, results_list) in enumerate(results_stopping.items()):
        ax = axes[idx]
        
        # Збіжність
        histories = [r['history']['global_best'] for r in results_list]
        min_len = min(len(h) for h in histories)
        truncated_histories = [h[:min_len] for h in histories]
        
        mean_history = np.mean(truncated_histories, axis=0)
        
        iterations = range(min_len)
        ax.semilogy(iterations, mean_history, linewidth=2)
        
        # Позначення точки зупинки
        avg_iterations = np.mean([r['iterations'] for r in results_list])
        ax.axvline(x=avg_iterations, color='red', linestyle='--', alpha=0.7)
        ax.text(avg_iterations, ax.get_ylim()[1]*0.9, 
                f'Stop: {avg_iterations:.0f}', 
                rotation=90, verticalalignment='top')
        
        ax.set_title(f"{criterion_name}", fontsize=12, fontweight='bold')
        ax.set_xlabel("Ітерація")
        ax.set_ylabel("Найкраще значення (log)")
        ax.grid(True, alpha=0.3)
        
        # Статистика
        best_values = [r['best_value'] for r in results_list]
        iterations_list = [r['iterations'] for r in results_list]
        times = [r['time'] for r in results_list]
        
        stats_text = (f"Mean value: {np.mean(best_values):.2e}\n"
                     f"Avg iterations: {np.mean(iterations_list):.0f}\n"
                     f"Avg time: {np.mean(times):.2f}s")
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                verticalalignment='top', fontsize=8,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle("Порівняння критеріїв зупинки", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("pso_stopping_criteria.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    plot_comparison_table(results_stopping, "Порівняння критеріїв зупинки")
    
    # Експеримент 6: Детальний аналіз оптимальної конфігурації
    print("\n" + "="*80)
    print("ЕКСПЕРИМЕНТ 6: Детальний аналіз оптимальної конфігурації".center(80))
    print("="*80)
    
    config_best = {
        'dim': 30,
        'n_particles': 30,
        'bounds': (-100, 100),
        'w': (0.9, 0.4),  # Найкраща схема
        'c1': 1.5,
        'c2': 1.5,
        'max_iter': max_iter,
        'v_max': 40,  # Оптимальне обмеження
        'w_scheme': 'linear',
        'topology': 'gbest',  # Найкраща топологія
        'boundary_method': 'reflection'  # Найкращий метод обробки меж
    }
    
    # Запуск з детальним логуванням
    print("\nЗапуск PSO з оптимальними параметрами:")
    for key, value in config_best.items():
        print(f"  {key}: {value}")
    
    result_detailed = run_single_experiment(config_best, seed=42, verbose=True)
    
    # Візуалізація траєкторій
    plot_particle_trajectories_2d(
        result_detailed,
        save_path="pso_particle_trajectories.png"
    )
    
    # Анімація
    print("\nСтворення анімації...")
    anim = animate_particles_2d(
        result_detailed,
        save_path="pso_animation.gif"
    )
    
    # Загальна таблиця всіх методів
    print("\n" + "="*80)
    print("ЗАГАЛЬНЕ ПОРІВНЯННЯ ВСІХ МЕТОДІВ".center(80))
    print("="*80)
    
    # Збереження всіх результатів для фінальної таблиці
    all_results_summary = {}
    all_results_summary.update(results_w_schemes)
    all_results_summary.update(results_vmax)
    all_results_summary.update(results_boundary)
    all_results_summary.update(results_topology)
    
    # Фінальний висновок
    print("\n" + "="*80)
    print("ВИСНОВКИ ТА РЕКОМЕНДАЦІЇ:".center(80))
    print("="*80)

if __name__ == "__main__":
    main()