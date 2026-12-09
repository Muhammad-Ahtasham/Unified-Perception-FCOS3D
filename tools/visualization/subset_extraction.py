import os,shutil


def rename_folders(root_dir,new_dir):
    for root, dirs, files in os.walk(root_dir):
        # print(root, dirs, files)
        if files:
            dir_name = os.path.basename(root)    
            print(dir_name)
            if dir_name == r'前视(左)':
                for file in files:
                    new_name = 'camera1.' + file
                    shutil.copy(root+'/'+file,new_dir+ '/'+new_name)
            elif dir_name == r'后视':
                for file in files:
                    new_name = 'camera9.' + file
                    shutil.copy(root+'/'+file,new_dir+ '/'+new_name)
            elif dir_name == r'前视(右)':
                for file in files:
                    new_name = 'camera2.' + file
                    shutil.copy(root+'/'+file,new_dir+ '/'+new_name)
            elif dir_name == r'(后面)左侧前视':
                for file in files:
                    new_name = 'camera7.' + file
                    shutil.copy(root+'/'+file,new_dir+ '/'+new_name)
            elif dir_name == r'前右视':
                for file in files:
                    new_name = 'camera4.' + file
                    shutil.copy(root+'/'+file,new_dir+ '/'+new_name)            
            elif dir_name == r'前左视':
                for file in files:
                    new_name = 'camera3.' + file
                    shutil.copy(root+'/'+file,new_dir+ '/'+new_name)
            elif dir_name == r'(后面)右侧前视':
                for file in files:
                    new_name = 'camera8.' + file
                    shutil.copy(root+'/'+file,new_dir+ '/'+new_name)
            elif dir_name == r'左侧后视':
                for file in files:
                    new_name = 'camera5.' + file
                    shutil.copy(root+'/'+file,new_dir+ '/'+new_name)
            elif dir_name == r'雷达':
                for file in files:
                    new_name = 'lidar.' + file
                    shutil.copy(root+'/'+file,new_dir+ '/'+new_name)
            elif dir_name == r'右侧后视':
                for file in files:
                    new_name = 'camera6.' + file
                    shutil.copy(root+'/'+file,new_dir+ '/'+new_name)
            else: print('wrong names')
            


root_directory = "/data8t_1/lina.li/交付结果-20241224"
new_dir = '/data8t_1/lina.li/aicc_test_data'
os.makedirs(new_dir,exist_ok=True)
rename_folders(root_directory,new_dir)