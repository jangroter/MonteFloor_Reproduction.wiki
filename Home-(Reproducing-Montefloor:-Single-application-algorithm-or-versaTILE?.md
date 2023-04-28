**Things to consider, add or improve**
* check introduction if montefloor is properly explained
* Mask R-CNN explanation
* training time for Mask R-CNN network/results with various training times
* generalizability 
* conclusion: write more about making code friendly to reproduce? Training times? Any more themes/items to add?
* adding more illustrations?


***
Welcome to the MonteFloor_Reproduction wiki!
This wiki/blogpost will cover why the reproduction project was done, how the reproducibility was achieved, and will cover some important outputs and insights.

# Introduction
The Machine Learning field is seeing an explosion in interest. Research output within this field is only growing, and while this is a net positive, several concerning trends are also coming about as a result of this rapid growth and development [Z. C. Lipton et al., [Troubling Trends in Machine Learning Scholarship](https://arxiv.org/abs/1807.03341)]. To ensure that ML research is both transparent and reproducible, good practices need to be followed, one of which is reproducibility of results. This blogpost will cover [**MonteFloor**](https://arxiv.org/abs/2103.11161), a state-of-the art floor plan reconstruction project, and show how some of its results were reproduced by breaking the project down into simpler blocks.

# Montefloor
Authored by researchers at TU Graz, [MonteFloor](https://arxiv.org/abs/2103.11161) proposes a floor plan reconstruction algorithm. 3D point clouds are used as an input, from which density maps are derived. These are then segmented into room masks by [Mask R-CNN](https://openaccess.thecvf.com/content_iccv_2017/html/He_Mask_R-CNN_ICCV_2017_paper.html), polygonised minimally (using the [Ramer-Douglas-Peucker algorithm](https://utpjournals.press/doi/10.3138/FM57-6770-U75U-7727)) to generate room proposals, the optimum of which is found using a Monte Carlo Tree Search algorithm.

***
![image](https://user-images.githubusercontent.com/36501119/232041715-3389cad5-1b75-42c0-821d-0a9cc0b4bc08.png)
                   _Figure 1: MonteFloor methodology visualized [link to paper](https://arxiv.org/abs/2103.11161)_
***
One of the reasons for this project's selection is its interesting input data format (3D point clouds) which is a common output for applications such as drone swarms, which could be used to find the internal structure of a given building. Another feature of interest was the lack of finding room corners, and instead using segmentation and polygonization - this seemed to show promise in terms of generalizability to other applications (such as external building shape) because then the approach is agnostic to what kind of structure it is polygonizing.


# Reproduction Project Scope and Method
This project is done by a group of 4 for the TU Delft Deep Learning course. The scope of the project, at the beginning, was phrased as:
1. Reproduce as much of the code as feasible
2. Test generalizability to other datasets
3. Draw conclusions and insights on the method, as well as reproducibility projects in general

# Group Work Methodology and Results
The group of 4 was split on different blocks of the process.
The output, in short, is an implementation capable of polygonizing the Mask R-CNN output. While the MCTS was not implemented due to time constraints, the main outputs were that:
1. Mask R-CNN can indeed be trained on the data supplied by the MonteFloor creators, and performs well on the supplied data and decently on other datasets
2. Recreating the sub algorithms using accessible Python libraries is feasible

## Training of the Mask R-CNN network
### Loading the Mask R-CNN network
To train the Mask R-CNN network the openly available implementation of Mask R-CNN of pytorch is used. This model is loaded in train mode using the following code:

```python
import torch
import torchvision.models.detection as models

model = models.maskrcnn_resnet50_fpn()
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

model.to(device)
optimizer = torch.optim.AdamW(params=model.parameters(), lr=1e-5)
model.train()
```
### Pre-processing the required input, adapting the data-set class
To train the model it requires an input image (which can be any size) and a corresponding target. This target is a 3-tuple consisting of the corresponding mask, bounding-box and class. The original dataset of MonteFloor (obtained from the [HEAT repository](https://github.com/woodfrog/heat)) contains the rooms as a class vector with different integers for the pixels corresponding to a specific room. Therefore some functionality is added to the dataset class to generate binary masks, bounding-boxes and classes for the target values. The masks are generated using:

```python
    def get_masks(self, sample):
        num_masks = int(np.max(sample['room_map']))
        mask_map = torch.tensor(sample['room_map'])

        # Create a one-hot encoding of the mask_map
        one_hot_map = torch.nn.functional.one_hot(mask_map.long(), num_classes=num_masks+1)

        # Convert one-hot map to binary masks
        binary_masks = one_hot_map.permute(2, 0, 1).to(torch.uint8)

        return binary_masks[1:]
```
This code looks at the maximum number observed in the vector map to determine the total number of rooms in the image. Then it converts the map to a one-hot encoded map and finally returns all binary maps except the first one (which contains a mask for all pixels that don't belong to any room).

These masks are then used to determine the bounding boxes corresponding to each room using a build-in function from torchvision, including an except statement to catch potential entries in the original dataset that might have no rooms labeled at all:

```python
    def get_boxes(self, masks, item):
        try:
            boxes = torchvision.ops.masks_to_boxes(masks)
        except:
            print(item)
        return boxes
```

Finally the class labels are irrelevant for the scope of this project (but could be interesting in the future to distinguish between living rooms and kitchens for example). Therefore they are all set to '1':

```python
    def get_labels(self, sample):
        num_labels = int(np.max(sample['room_map']))
        labels = torch.ones(num_labels).type(torch.int64)
        return labels
```
All of these functionalities are build into the data-set class in MF_loader.py

### Generating the custom dataloader
The next step is to create a dataloader that can be used by the training loop to sample batches from the corresponding dataset. This dataloader is primarily based on the dataloader provided in the HEAT repository, which they used to evaluate their method on the same dataset as MonteFloor. This dataloader is contained in the MFLoader class in MFLoader.py and uses the Dataloader class from pytorch. This Dataloader requires a collate_fn() function that specifies how individual samples should be collated/combined into a batch during sampling. As we have changed the underlying datastructure of the dataset, this means that we also have to change the collate_fn function in the dataloader:

```python
    def collate_fn(self, samples):
        images = []
        targets = []
        
        for sample in samples:
            images.append(torch.tensor(sample[0], dtype=torch.float32).view(1,256,256))
            targets.append({
                'boxes': torch.tensor(sample[1]['boxes'], dtype=torch.float32),
                'labels': torch.tensor(sample[1]['labels'], dtype=torch.int64),
                'masks': torch.tensor(sample[1]['masks'], dtype=torch.uint8),
            })
        
        return images, targets
```
What this does is generate two lists, one for the inputs and one for the target outputs and goes through the samples to separate input from output and convert them to the correct type. In this case images is a list of input images and targets is a list of dicts containing the masks, bounding-boxes and labels per input. With this implemented we can start training the model.

### Training the model:
To keep track of the losses during training we define a function for the exponentially weighted moving average (EWMA) this allows of to monitor the progress of the loss with less noise and without requiring all losses to be stored:

```python
def ewma(prev,curr,beta=0.9):
   return beta*prev + (1-beta)*curr
```

Now it is time for the actual training loop, remember that we already loaded the model in training mode, so we can just loop through the data set for 50 epochs with a batch size of 1 (as is done in the original paper):

```python
i = -1
for epoch in range(n_epochs):
   for images, targets in dataloader:
      # Forward pass
      loss_dict = model(images, targets)
      losses = sum(loss for loss in loss_dict.values())
      
      # Backward pass
      optimizer.zero_grad()
      losses.backward()
      optimizer.step()

      if i == -1:
         # no bias correction is implemented, instead EWMA is initialized with a previous value equal to the current value
         loss = ewma(losses.item(),losses.item()) 
      else:
         loss = ewma(loss,losses.item())
      
      if i % 50 == 0:
         print(f'{100*i/3000.}% of epoch {epoch+1}/{n_epochs} completed, loss: {loss}')
         torch.save(model.state_dict(), 'weights_maskrcnnV2')
      
      i += 1
```
The entire training script can be seen in the trainer.py file on the [github](https://github.com/jangroter/MonteFloor_Reproduction).
After the 50 epochs are done you should now have a fully trained Mask R-CNN network capable of reproducing the results shown in this blog!

## Polygonization Methodology
The bounds of the segmented room objects can also be represented as a set of coordinates - this is the polygonization step. 
To begin, the relevant functions are imported, and the output of trained Mask R-CNN (from the `output_generator.py` file) is opened as follows:
```python
import numpy as np
import matplotlib.pyplot as plt
import rdp
import pickle
import cv2

with open("out.pkl", "rb") as file:
    input = pickle.load(file)
```
where `input` refers to the room segment masks output.

Following this, the room segments are looped through and made into `numpy` arrays as follows:
```python
for i in room_segments:
        output_mask = (
            input[0]["masks"][i, 0].detach().numpy()
        )  # make the masks into numpy arrays
```

Then, the masks are binarized in order to find their contours. `OpenCV`'s `findContours` function is used on the binary masks for this, and then the contour containing the maximum is extracted for further use. 
```python
        output_mask[(output_mask <= 1) & (output_mask > 0.4)] = 1  # binarize
        # output_mask[(output_mask != 1)] = 0  # all other vals to zero
        binary_mask = (output_mask).astype(np.uint8)  #
        contours, _ = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )  # use OpenCV to find contours
        top_contour = max(contours, key=cv2.contourArea)
        point_list = [`
            tuple(point[0]) for point in top_contour
        ]  # just pick the outermoust contour of max values
```
These are visualized as follows:
image here

Following from this, as seen in the `MonteFloor` paper, the Ramer-Douglas-Peucker algorithm is used to reduce the number of points in the bounding polygon and thus simplify it:
```python
        point_list_rdp = list(
            rdp.rdp(point_list, epsilon=2)
        )  # Use Ramer-Douglas-Peucker algorithm to simplify the polygon. Epsilon value determines degree of simplification.
        point_list.append(point_list[0])
        point_list_rdp.append(point_list_rdp[0])
```
Finally, the resulting room polygons can be plotted over the room masks:
```python
        # PLOT
        plottable_base = list(zip(*point_list))  # base polygon from cv2 contour
        plottable_rdp = list(zip(*point_list_rdp))

        plt.plot(plottable_rdp[0], plottable_rdp[1])
        plt.scatter(plottable_rdp[0], plottable_rdp[1])
        masks = np.zeros_like(input[0]["masks"][0].view(256, 256).detach().numpy())

        for i in range(len(input[0]["labels"])):
            if input[0]["scores"][i] > 0.9:
                masks += input[0]["masks"][i].view(256, 256).detach().numpy()
plt.imshow(masks)
plt.show()
```

# Results of Reproduction
As mentioned, the extent of the reproduction is limited to the Mask R-CNN retraining for room segmentation, and the polygonization of resulting segments.
Before we dive into the results of the final trained model, lets first take a look at the evolution of the output during training. This already shows that even within a single epoch there is a lot of progress made on the quality of the outputs:
***
<img width="500" alt="Screenshot 2023-04-21 at 15 37 02" src="https://user-images.githubusercontent.com/47716241/233650359-0387f912-e3d9-4a3e-b06b-43deae4fbdbe.png">
_Figure 2: Mask R-CNN output over training time_

***

The final trained model is capable of generating successful floorplans on a wide range of different floor structures. Often the output masks are already very close to the ground-truth without any of the polygonization or MCTS, raising the question if with more training these additional steps might become obsolete. Some of the input-output pairs of the test set are shown in the following figure:

***
![results](https://user-images.githubusercontent.com/47716241/233648753-769cb721-1be6-4b49-8bf0-05e644a74ed5.png)
_Figure 3: Our trained Mask R-CNN output from several floor density maps_
***

The polygonized result is seen in the figure below:

***
![rooms](https://user-images.githubusercontent.com/36501119/234370591-ef822614-e2d0-49a9-a11a-1fdfd38b074c.png)
_Figure 4: Polygon results after Ramer-Douglas-Peucker algorithm_
***


# Generalizability to other datasets
Now, it is important to investigate to what extent this model will generalize to other datasets.
Therefore we used the RPLAN dataset from [W. Wu et al., [Data-driven interior plan generation for residential buildings](https://dl.acm.org/doi/abs/10.1145/3355089.3356556)]. They generate floorplans through an encoder-decoder network and created a dataset of potential floorplans of more than 80,000 datapoints.
The dataset format makes use of the 4 png channels to indicate exterior walls, room types, distinct rooms and area which must be pre-processed into a flat png in order to fit the Mask R-CNN input format.
Figure 5 shows the original flattened image in the top middle with two processed, coloured versions to either side. Below each coloured version the black and white (and inverse) input to our Mask R-CNN is displayed with their respective output.

The figure clearly shows that pre-processing input to match our training data produces the best results while at the same time inversing the black and white values seem to clearly affect the performance.
***
![Comparison](https://user-images.githubusercontent.com/5969061/234367206-202f6e62-49ba-4380-bcb7-65e88aa658eb.png)
_Figure 5: RPLAN pre-processing impact on mask performance_
***

# Limitations and weaknesses
The approach used up to the Monte Carlo Tree Search step is robust, and trained correctly, the combination of polygonization and Mask R-CNN and polygonization of room boundaries yields promising results. The approach, like any other, presents weaknesses, which shall be discussed below.


## Generalizability for non-empty isometric view rooms
The approach has difficulty generalizing for non-empty rooms that are not viewed directly from above. For example, take the following image:

***
![house](https://user-images.githubusercontent.com/36501119/232055922-31036115-0902-49a8-b7c3-d9d4292cce10.png)
***

As can be seen, the room is not empty, and is presented at an angle.
Mask R-CNN's output (pictured right) also shows a large density increase where objects are present. The polygonized output is seen below:

***
![failure](https://user-images.githubusercontent.com/36501119/233933094-5ffc280d-1a54-42bd-9071-5f84e67ad84d.png)
***

This is a suboptimal result - some of the room segments have not been segmented correctly and are not salvageable. As seen in the image, there is some noise in the density map due to objects being present in the photo, and the room being displayed at an angle. 
Understandably, this occurs because Mask R-CNN was trained on empty room density maps, and this is already a flattened image. If a proper 3D map were provided, then the issue would be mitigated by flattening to a density map similar to the original pre-processing step. In addition, such items can be filtered if the _connected points in the vertical direction do not exceed a certain height_.

# Difficulties experienced during the reproduction of Montefloor
During the reproduction several challenges have been encountered at every separate step when attempting to reproduce or run parts of the original  MonteFloor code. 

Firstly, there is no active repository connected to the paper. Due to our timing window for this reproduction project we decided on partially implementing the components ourselves. Our architecture is based on descriptions from the paper and thus led us to a Mask R-CNN and a polygonization step.   
Secondly, the datasets were not easily available on GitHub, as was the case for some of the code. This was given on request by the project authors, thus was again a minor hurdle.   
Thirdly, although the author graciously provided us with code, weights and data they noted the state of the repository was still messy. We got the code partially running, but due to time constraints did not fully run the MonteFloor stack.  
Issues and difficulties specific to the elements of the architecture that we reproduced will now be discussed.

## Difficulties with Mask R-CNN
Mask R-CNN is a state-of-the art model for instance segmentation in images. Thus, it is used in MonteFloor (and several other floor plan reconstruction projects) as a pre-processing step for the input data.
The first difficulty arises when attempting to train the model. Obtaining the dataset proved difficult as it originally consists of terabytes of RGB-D point clouds that need to be processed into flattened density maps. Luckily the pre-processed MonteFloor dataset was retrieved through the HEAT repository which alleviated us from that immense task. 
Another bump in the road was the training procedure; training the 50 epochs took 7 days on a 2022 MacBook Air.

## Difficulties with Polygonization
Polygonization itself is simple to do with a clear output. However, it was quickly seen that there existed no set of optimal parameters (or method) with which to perform it. First, the segmented output from Mask R-CNN is not perfectly rectangular nor uniform in value across the image - for this reason, setting a lower bound for what is considered 'floor' becomes difficult. Next, the Ramer-Douglas-Peucker algorithm is used to simplify the resulting polygon - that is, reduce the number of vertices. This process relies on an `epsilon` value, which also needed to be tuned for. This again was dependent on the original polygon and Mask R-CNN output, for which reason it was difficult to set. 


# Insights, Conclusion and Recommendations
This reproducibility project highlights several challenges within the Machine Learning domain. Firstly, achieving reproducibility is not as straightforward as it seems, both from the perspective of the original author and from the perspective of those trying to obtain the same results. The author must make the code available, but datasets used are often not as easily accessible and thus make it difficult to make approaches sharable without restrictions and hurdles. 
From the perspective of the people doing the reproduction of results, this makes it equally difficult, since they need to work around parts of the model that may not be immediately accessible, particularly when there are time constraints. 

Another conclusion to be made is that generalizability is difficult to obtain with any ML project. While the early stages of this algorithm work well for the types of data it was trained on, the overall issue is that it falls apart when more 'difficult' data is presented (as seen in the limitations section). 

The recommendations are therefore twofold - the domain of Machine Learning and AI needs continued development to achieve higher generalizability - in the case of Montefloor, the foundation is very strong and continues to be improved upon in terms of this metric. The second recommendation is to keep data and code accessible for future researchers: while the group is aware that certain data needs to be closed for commercial purposes, research needs to remain open so that comparisons can be made easily, checks can be performed quickly and progress continues in the right direction.
