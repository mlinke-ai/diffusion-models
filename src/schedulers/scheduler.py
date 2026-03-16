SMALL = 1e-8

class Scheduler:
    def __init__(self):
        raise NotImplementedError()
        
    def noise_step(self):
        raise NotImplementedError()
        
    def add_noise(self):
        raise NotImplementedError()
        
    def denoise_step(self):
        raise NotImplementedError()
        
    def remove_noise(self):
        raise NotImplementedError()
        
    def get_betas(self):
        raise NotImplementedError()
        
    def get_alphas(self):
        raise NotImplementedError()
        
    def get_alphas_bar(self):
        raise NotImplementedError()
        
    def get_sigmas(self):
        raise NotImplementedError()
        
    def get_tau(self):
        raise NotImplementedError()
        
    def get_P(self):
        raise NotImplementedError()
