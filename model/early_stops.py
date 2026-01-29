import torch

def save_checkpoint(model, saved_model_file):
    r"""Store the model parameters information and training information.

    Args:
        epoch (int): the current epoch id

    """
    state = {'state_dict': model.state_dict()}
    torch.save(state, saved_model_file)

class EarlyStopping:
    def __init__(self, patience: int = 10, higher_is_better=True, saved_model_file: str = 'checkpoint.pt'):
        self.patience = patience
        self.higher_is_better = higher_is_better
        self.saved_model_file = saved_model_file

        self.best_score = None
        self.counter = 0
        self.should_stop = False

    def check(self, current_score, model) -> bool:
        if self.best_score is None:
            self.best_score = current_score
            save_checkpoint(model, self.saved_model_file)
            return False, self.counter
        
        improved = current_score > self.best_score if self.higher_is_better else current_score < self.best_score

        if improved:
            self.best_score = current_score
            save_checkpoint(model, self.saved_model_file)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop, self.counter
    

