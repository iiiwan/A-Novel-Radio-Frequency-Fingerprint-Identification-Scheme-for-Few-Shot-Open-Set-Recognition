% Use h5disp('filename') to check out the detail information in .h5 file
data = h5read('F:\Material_master\LoRa_RFFI\dataset\Train\dataset_training_aug.h5','/data');
label = h5read('F:\Material_master\LoRa_RFFI\dataset\Train\dataset_training_aug.h5','/label');