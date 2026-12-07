"""Q3.4: beam search decoding.

Greedy decoding keeps one partial caption and always adds the most probable next token. Beam
search keeps the `beam_size` partial captions with the highest log-probability, extends each of
them with every token of the vocabulary, and again keeps the best `beam_size`. A caption that
produces <eos> is finished and set aside. With beam_size = 1 it is exactly greedy decoding.

    finished = beam_search(model, image, vocab, beam_size=3)     # one image
    ids = best_caption(finished, length_norm=True)
    captions = generate_beam(model, image_loader, vocab, beam_size=3)   # a whole split
"""

import math

import torch
import torch.nn.functional as F

from part3.caption import MAX_LENGTH


@torch.no_grad()
def beam_search(model, image, vocab, beam_size, max_length=MAX_LENGTH):
    """Beam search for one image (3, 64, 64). The model must be in eval mode.

    Returns the finished captions as a list of (ids, log_prob): ids are the generated token ids
    (without <bos>, ending with <eos>), and log_prob = log p(ids | image), the sum of the
    log-probabilities of every token. There are beam_size of them, unless max_length was
    reached first: then the unfinished beams are returned too (without <eos>).
    """
    h = model.start(image.unsqueeze(0))                           # (1, 1, hidden): one beam
    beams = [[]]                                                  # the token ids of each beam
    scores = torch.zeros(1, device=image.device)                  # log p of each beam
    last = torch.tensor([vocab.bos_id], device=image.device)      # the last token of each beam
    finished = []

    for _ in range(max_length):
        logits, h = model.step(last, h)                           # (n, V), (1, n, hidden)
        log_probs = F.log_softmax(logits, dim=1)                  # log p(next token | beam)
        candidates = scores.unsqueeze(1) + log_probs              # (n, V): log p of beam + token

        # the best k extensions over all beams, where k = the beams that are not finished yet
        k = beam_size - len(finished)
        vocab_size = log_probs.shape[1]
        top_scores, top_indices = candidates.flatten().topk(k)

        new_beams, new_scores, new_last, parents = [], [], [], []
        for score, index in zip(top_scores.tolist(), top_indices.tolist()):
            parent = index // vocab_size                          # which beam it extends
            token = index % vocab_size                            # with which token
            ids = beams[parent] + [token]
            if token == vocab.eos_id:
                finished.append((ids, score))
            else:
                new_beams.append(ids)
                new_scores.append(score)
                new_last.append(token)
                parents.append(parent)

        beams = new_beams
        if not beams:                                             # all beam_size have finished
            break
        scores = torch.tensor(new_scores, device=image.device)
        last = torch.tensor(new_last, device=image.device)
        h = h[:, parents]                                         # each beam keeps its parent's state

    for ids, score in zip(beams, scores.tolist()):                # max_length reached
        finished.append((ids, score))
    return finished


def best_caption(finished, length_norm):
    """The ids of the best finished caption: the highest log-probability, or, with length_norm,
    the highest log-probability divided by the number of tokens (<eos> included)."""
    best_ids, best_score = None, -math.inf
    for ids, log_prob in finished:
        score = log_prob
        if length_norm:
            score = log_prob / len(ids)
        if score > best_score:
            best_ids, best_score = ids, score
    return best_ids


@torch.no_grad()
def generate_beam(model, loader, vocab, beam_size):
    """Beam search for every image of an image loader, in order. The search does not depend on
    the ranking, so it runs once and gives both: {False: captions ranked by log-probability,
    True: captions ranked with length normalization}, each caption a list of tokens."""
    model.eval()
    device = next(model.parameters()).device
    captions = {False: [], True: []}
    for images, _ in loader:
        for image in images.to(device):
            finished = beam_search(model, image, vocab, beam_size)
            for length_norm in (False, True):
                captions[length_norm].append(vocab.decode(best_caption(finished, length_norm)))
    return captions
