# the file defines the template of the baseline class
class Baseline:
    def __init__(self, graph, depots, cities, distance, drone, limit, speed):
        """初始化算法共同使用的图、实例、距离和无人机参数。

        输入：道路图、仓库节点、客户节点、完整距离字典、无人机数量、续航和速度比。
        输出：无；参数保存为实例属性供具体算法使用。
        """
        self.graph = graph
        self.depots = depots
        self.cities = cities
        self.distance = distance
        # 原代码引用了未定义变量 name，导致任何算法在构造阶段直接报错。
        self.name = self.__class__.__name__
        self.drone = drone
        self.limit = limit
        self.speed = speed

    def convert(self, solution):
        # all the solution should be in the format
        # {'truck': [node1, node2, ...], 'drone': [[[node1, city, node2], ...], ...]}
        # not necessarily to implement this method
        pass

    def solve(self):
        raise NotImplementedError
