import json
from os.path import join

# trainset[0] = {
#     "img_id": '06171',
#     "height": image_height,
#     "width": image_width,
#     "person_bboxes": [[p1_cord], [p2_cord]],
#     "union_bbox": [u_cord],
#     "relation_gt": 1,
# }

def pair2union(box1, box2):
    return [min(box1[0], box2[0]), min(box1[1], box2[1]), max(box1[2], box2[2]), max(box1[3], box2[3])]

# image: h, w and bbox
with open('projects/transocial/data/pisc/annotation_image_info.json', 'r') as f:
    anno_o = json.load(f)
anno = {str(s['id']):{'height': s['imgH'], 'width': s['imgW'], 'bbox': s['bbox'] } for s in anno_o}

# for relation classification
with open('projects/transocial/data/pisc/relationship.json', 'r') as f:
    relation_label = json.load(f)
with open('projects/transocial/data/pisc/relationship_split/relation_trainidx.json', 'r') as f:
    relation_trainidx = json.load(f)
with open('projects/transocial/data/pisc/relationship_split/relation_testidx.json', 'r') as f:
    relation_testidx = json.load(f)

# for domain classification
with open('projects/transocial/data/pisc/domain.json', 'r') as f:
    domain_label = json.load(f)
with open('projects/transocial/data/pisc/domain_split/trainidx.json', 'r') as f:
    domain_trainidx = json.load(f)
with open('projects/transocial/data/pisc/domain_split/testidx.json', 'r') as f:
    domain_testidx = json.load(f)

relation_trainset, relation_testset, domain_trainset, domain_testset = [], [], [], []

for labelset, idxset, splitset in zip(
    [relation_label, relation_label, domain_label, domain_label],
    [relation_trainidx, relation_testidx, domain_trainidx, domain_testidx], 
    [relation_trainset, relation_testset, domain_trainset, domain_testset]
    ):
    for idx in idxset:
        for pair, label in labelset[idx].items():
            pair = [int(i) for i in pair.split(' ')]
            union_bbox = pair2union(anno[idx]['bbox'][pair[0]-1], anno[idx]['bbox'][pair[-1]-1])
            sample = {
                'img_id': '%05d' % int(idx),
                'height': anno[idx]['height'],
                'width': anno[idx]['width'],
                'bboxes': anno[idx]['bbox'],
                'person_idxs': [int(pair[0])-1, int(pair[-1])-1],
                # 'person_bboxes': [anno[idx]['bbox'][int(pair[0])-1], anno[idx]['bbox'][int(pair[-1])-1]],
                # 'union_bbox': union_bbox,
                'relation_gt': label-1,
            }
            splitset.append(sample)

print("PISCdataset have {} imgs.".format(len(anno)))
print("For relation cls: {} imgs/ {} samples for training, {} imgs/ {} samples for test.".format(
    len(relation_trainidx), len(relation_trainset), len(relation_testidx), len(relation_testset)))
print("For domain cls: {} imgs/ {} samples for training, {} imgs/ {} samples for test.".format(
    len(domain_trainidx), len(domain_trainset), len(domain_testidx), len(domain_testset)))

# save final meta anno
for split_name, splitset in zip(
    ['relation_trainset', 'relation_testset', 'domain_trainset', 'domain_testset'], 
    [relation_trainset, relation_testset, domain_trainset, domain_testset]
    ):
    with open('./pisc_'+split_name+'.json', 'w') as f:
        json.dump(splitset, f)
