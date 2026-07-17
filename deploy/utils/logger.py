class SimpleLogger(dict):
    def __init__(self) -> None:
        super().__init__()

    def log(self, key, value):
        if key not in self:
            self[key] = []
        
        self[key].append(value)
            
    def get(self, key):
        return self[key]
    
    def clear(self):
        self.clear()
    
    
if __name__ == '__main__':
    sl = SimpleLogger()
    sl.log('a', 1)
    sl.log('a', 2)
    sl.log('b', 3)
    sl.log('b', 4)
    print(sl)
