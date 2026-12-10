# Q3.4: beam search decoding.
# Beam search keeps the beam_size partial captions with the highest log-probability, extends each
# with every token, and again keeps the best beam_size. A caption that produces <eos> is finished
# and set aside. With beam_size = 1 it is exactly greedy decoding.

import math

import torch
import torch.nn.functional as F

from part3.caption import MAX_LENGTH


# Beam search for one image (3, 64, 64); the model must be in eval mode.
# Returns the finished captions as a list of (ids, log_prob), where ids end with <eos> and
# log_prob = log p(ids | image). If max_length is reached first, the unfinished beams are added too.
@torch.no_grad()
def beam_search(model, image, vocab, beam_size, max_length=MAX_LENGTH):
    device = image.device
    # start with a single beam: no tokens yet, log p = 0, last token <bos>
    h = model.start(image.unsqueeze(0))                 # (1, 1, hidden), or (h, c) for an LSTM
    beams = [[]]                                        # the token ids of each beam
    scores = torch.zeros(1, device=device)              # log p of each beam
    last = torch.tensor([vocab.bos_id], device=device)  # the last token of each beam
    finished = []

    for step in range(max_length):
        logits, h = model.step(last, h)                 # (n, V), (1, n, hidden)
        log_probs = F.log_softmax(logits, dim=1)        # log p(next token | beam)
        # candidates[b, t] = log p of beam b followed by token t
        candidates = scores.unsqueeze(1) + log_probs

        # the best k extensions over all beams, where k = the beams that are not finished yet
        k = beam_size - len(finished)
        vocab_size = log_probs.shape[1]
        top = candidates.flatten().topk(k)
        top_scores = top.values.tolist()
        top_indices = top.indices.tolist()

        new_beams = []
        new_scores = []
        new_last = []
        parents = []
        for j in range(k):
            score = top_scores[j]
            parent = top_indices[j] // vocab_size       # which beam it extends
            token = top_indices[j] % vocab_size         # with which token
            ids = beams[parent] + [token]
            if token == vocab.eos_id:
                finished.append((ids, score))
            else:
                new_beams.append(ids)
                new_scores.append(score)
                new_last.append(token)
                parents.append(parent)

        beams = new_beams
        # stop when all beam_size captions have finished
        if len(beams) == 0:
            break
        scores = torch.tensor(new_scores, device=device)
        last = torch.tensor(new_last, device=device)
        # each beam keeps the state of the beam it came from (an LSTM state is the pair (h, c))
        if isinstance(h, tuple):
            h = (h[0][:, parents], h[1][:, parents])
        else:
            h = h[:, parents]

    # max_length reached: the unfinished beams count too
    scores = scores.tolist()
    for j in range(len(beams)):
        finished.append((beams[j], scores[j]))
    return finished


# The ids of the best finished caption: by log-probability, or by log-probability / length.
def best_caption(finished, length_norm):
    best_ids = None
    best_score = -math.inf
    for ids, log_prob in finished:
        score = log_prob
        if length_norm:
            # the length counts <eos>
            score = log_prob / len(ids)
        if score > best_score:
            best_ids = ids
            best_score = score
    return best_ids


# Beam search for every image of an image loader, in order.
# The search does not depend on the ranking, so it runs once and gives both:
# {False: captions ranked by log-probability, True: ranked with length normalization}.
@torch.no_grad()
def generate_beam(model, loader, vocab, beam_size):
    model.eval()
    device = next(model.parameters()).device
    captions = {False: [], True: []}
    for images, _ in loader:
        for image in images.to(device):
            finished = beam_search(model, image, vocab, beam_size)
            for length_norm in [False, True]:
                ids = best_caption(finished, length_norm)
                captions[length_norm].append(vocab.decode(ids))
    return captions
