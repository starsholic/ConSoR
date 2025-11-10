import json
from os.path import join
import torchvision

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

# link single_person_img_id to person_coordinate
with open('../sg_attribute_train.txt', 'r') as f:
    bbox_train = f.readlines()
with open('../sg_attribute_eval.txt', 'r') as f:
    bbox_test = f.readlines()

img2cord = {}
for x in bbox_train+bbox_test:
    x = x.split(' ')
    if x[-3] in img2cord.keys():
        print('{} contains two person coord, choose later one.'.format(x[-3]))
    img2cord.update({
        x[-3].split('.')[0]: [int(x[2]), int(x[3]), int(x[2])+int(x[4]), int(x[3])+int(x[5])]
    })
print('PIPAdataset has annotated {} person bboxes.'.format(len(img2cord)))

# for domain 5 classification
root_dir = 'projects/transocial/data/pipa/train_test_eval_splits/relation_consistency3/'
with open(root_dir+'domain_single_body1_train_5.txt', 'r') as f:
    domain_single_body1_train_5 = f.readlines()
with open(root_dir+'domain_single_body2_train_5.txt', 'r') as f:
    domain_single_body2_train_5 = f.readlines()
with open(root_dir+'domain_single_body1_eval_5.txt', 'r') as f:
    domain_single_body1_test_5 = f.readlines()
with open(root_dir+'domain_single_body2_eval_5.txt', 'r') as f:
    domain_single_body2_test_5 = f.readlines()

# for relation 16 classification
with open(root_dir+'single_body1_train_16.txt', 'r') as f:
    single_body1_train_5 = f.readlines()
with open(root_dir+'single_body2_train_16.txt', 'r') as f:
    single_body2_train_5 = f.readlines()
with open(root_dir+'single_body1_eval_16.txt', 'r') as f:
    single_body1_test_5 = f.readlines()
with open(root_dir+'single_body2_eval_16.txt', 'r') as f:
    single_body2_test_5 = f.readlines()


domain_trainset, domain_testset, relation_trainset, relation_testset = [], [], [], []

valid_count, invalid_count = 0, 0
for meta, s1, s2 in zip(
    [domain_trainset, domain_testset, relation_trainset, relation_testset],
    [domain_single_body1_train_5, domain_single_body1_test_5, single_body1_train_5, single_body1_test_5], 
    [domain_single_body2_train_5, domain_single_body2_test_5, single_body2_train_5, single_body2_test_5]
    ):
    for l1, l2 in zip(s1, s2):
        try:
            img = torchvision.io.read_image(join('../image', '{}.jpg'.format(l1.split(' ')[-2].split('/')[-1][3:].split('.')[0])))
            h, w = img.shape[1], img.shape[2]
            cord1 = img2cord[l1.split(' ')[-2].split('/')[-1].split('.')[0]]
            cord1 = [min(cord1[0], w), min(cord1[1], h), min(cord1[2], w), min(cord1[3], h)]
            cord2 = img2cord[l2.split(' ')[-2].split('/')[-1].split('.')[0]]
            cord2 = [min(cord2[0], w), min(cord2[1], h), min(cord2[2], w), min(cord2[3], h)]
            assert l1.split(' ')[-2].split('/')[-1][3:] == l2.split(' ')[-2].split('/')[-1][3:]
            assert l1.split(' ')[-1] == l2.split(' ')[-1]

            meta.append({
                'img_id': l1.split(' ')[-2].split('/')[-1][3:].split('.')[0],
                'height': h,
                'width': w,
                'person_bboxes': [cord1, cord2],
                'union_bbox': pair2union(cord1, cord2),
                'relation_gt': int(l1.split(' ')[-1].strip('\n')),
            })
            valid_count += 1
        except:
            invalid_count += 1
            print("{} do not found corresponding coordinate.".format(l1.split(' ')[-2].split('/')[-1]))

print('PIPAdataset have {} pairs, {} invalid pairs.'.format(len(domain_trainset+domain_testset), invalid_count/2))
print('For domain cls: {} pairs for training, {} pairs for test.'.format(len(domain_trainset), len(domain_testset)))
print('For relation cls: {} pairs for training, {} pairs for test.'.format(len(relation_trainset), len(relation_testset)))

# save final meta anno
for split_name, splitset in zip(
    ['relation_trainset', 'relation_testset', 'domain_trainset', 'domain_testset'], 
    [relation_trainset, relation_testset, domain_trainset, domain_testset]
    ):
    with open('./pipa_'+split_name+'.json', 'w') as f:
        json.dump(splitset, f)
