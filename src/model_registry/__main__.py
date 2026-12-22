from .drift import DriftDetector
def main():
    d=DriftDetector(); print(d.check([0.1,0.2,0.3,0.4,0.5]*20,[0.6,0.7,0.8,0.9,1.0]*20))
if __name__=="__main__": main()
