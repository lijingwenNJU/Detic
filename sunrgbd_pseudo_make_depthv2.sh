python demo_sunrgbd_depthv2.py \
--config-file configs/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml \
--input desk \
--output out \
--vocabulary objects365 \
--form Coda \
--class_id custom \
--custom_vocabulary "human, sneakers, chair, hat, lamp, bottle, cabinet/shelf, cup, car, glasses, picture/frame, desk, handbag, street lights, book, plate, helmet, leather shoes, pillow, glove, potted plant,bracelet, flower, monitor, storage box, plants pot/vase, bench, wine glass, boots, dining table, umbrella, boat, flag, speaker, trash bin/can, stool, backpack, sofa, belt, carpet, basket, towel/napkin, slippers, bowl, barrel/bucket, coffee table, suv, toy, tie, bed, traffic light, pen/pencil, microphone, sandals,canned, necklace, mirror, faucet, bicycle, bread, high heels, ring, van, watch, combine with bowl, sink, horse,  fish, apple, traffic sign, camera, candle, stuffed animal, cake, motorbike/motorcycle, wild bird, laptop, knife,  cellphone, paddle, truck, cow, power outlet, clock, drum, fork, bus, hanger, nightstand, pot/pan, sheep, guitar, traffic cone, tea pot, keyboard, tripod, hockey stick, fan, dog, spoon, blackboard/whiteboard, balloon,  air conditioner, cymbal, mouse, telephone, pickup truck, orange, banana, airplane, luggage, skis, soccer,  trolley, oven, remote, combine with glove, paper towel, refrigerator, train, tomato, machinery vehicle, tent,  shampoo/shower gel, head phone, lantern, donut, cleaning products, sailboat, tangerine, pizza, kite, computer box,  elephant, toiletries, gas stove, broccoli, toilet, stroller, shovel, baseball bat, microwave, skateboard, surfboard,surveillance camera, gun, Life saver, cat, lemon, liquid soap, zebra, duck, sports car, giraffe, pumpkin, Accordion/keyboard/piano, radiator, converter, tissue, carrot, washing machine, vent, cookies, cutting/chopping board, tennis racket, candy, skating and skiing shoes, scissors, folder, baseball, strawberry, bow tie, pigeon, pepper, coffee machine, bathtub, snowboard, suitcase, grapes, ladder, pear, american football, basketball, potato, paint brush, printer, billiards, fire hydrant, goose, projector, sausage, fire extinguisher, extension cord, facial mask, tennis ball, chopsticks, Electronic stove and gas stove, pie, frisbee, kettle, hamburger, golf club, cucumber, clutch, blender, tong, slide, hot dog, toothbrush, facial cleanser, mango, deer, egg, violin, marker, ship, chicken, onion, ice cream,  tape, wheelchair, plum, bar soap, scale, watermelon, cabbage, router/modem, golf ball, pine apple, crane,  fire truck, peach, cello, notepaper, tricycle, toaster, helicopter, green beans, brush, carriage, cigar, earphone,  penguin, hurdle, swing, radio, CD, parking meter, swan, garlic, french fries, horn, avocado, saxophone, trumpet, sandwich, cue, kiwi fruit, bear, fishing rod, cherry, tablet, green vegetables, nuts, corn, key, screwdriver, globe,broom, pliers, hammer, volleyball, eggplant, trophy, board eraser, dates, rice, tape measure/ruler, dumbbell,hamimelon, stapler, camel, lettuce, goldfish, meat balls, medal, toothpaste, antelope, shrimp, rickshaw, trombone, pomegranate, coconut, jellyfish, mushroom, calculator, treadmill, butterfly, egg tart, cheese, pomelo, pig, race car, rice cooker, tuba, crosswalk sign, papaya, hair dryer, green onion, chips, dolphin, sushi, urinal, donkey, electric drill, spring rolls, tortoise/turtle, parrot, flute, measuring cup, shark, steak,poker card, binoculars, llama, radish, noodles, mop, yak, crab, microscope, barbell, Bread/bun, baozi, lion,red cabbage, polar bear, lighter, mangosteen, seal, comb, eraser, pitaya, scallop, pencil case, saw, table tennis paddle, okra, starfish, monkey, eagle, durian, rabbit, game board, french horn, ambulance, asparagus, hoverboard, pasta, target, hotair balloon, chainsaw, lobster, iron, flashlight" \
--confidence-threshold 0.4 \
--out_bbox_with_line \
--out_bbox_with_color \
--flag_depthanything_as_gt \
--depth_map_mask \
--seg_map_mask \
--floor_mask_in_ins \
--floor_mask_in_pc \
--src_path "/disk/deepdata/workspace/zxh_workspace/code/Detic-main/datasets/sunrgbd/OFFICIAL_SUNRGBD/SUNRGBD_RAW" \
--tgt_path "/disk/deepdata/workspace/zxh_workspace/code/Detic-main/datasets/sunrgbd/OFFICIAL_SUNRGBD/SUNRGBD/sunrgbd_trainval/sunrgbd_bbox_train" \
--opts MODEL.WEIGHTS models/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth \


#测试的20类："toilet, bed ,chair, sofa, dresser ,table ,cabinet, bookshelf, pillow, sink ,bathtub, refridgerator, desk, night stand, counter, door, curtain, box ,lamp ,bag"
# Ov3DET 的 365类, 对应vocabulary ：object365  "human, sneakers, chair, hat, lamp, bottle, cabinet/shelf, cup, car, glasses, picture/frame, \
# desk, handbag, street lights, book, plate, helmet, leather shoes, pillow, glove, potted plant,
# bracelet, flower, monitor, storage box, plants pot/vase, bench, wine glass, boots, dining table, 
# umbrella, boat, flag, speaker, trash bin/can, stool, backpack, sofa, belt, carpet, basket, towel/napkin, 
# slippers, bowl, barrel/bucket, coffee table, suv, toy, tie, bed, traffic light, pen/pencil, microphone, sandals,
# canned, necklace, mirror, faucet, bicycle, bread, high heels, ring, van, watch, combine with bowl, sink, horse, 
# fish, apple, traffic sign, camera, candle, stuffed animal, cake, motorbike/motorcycle, wild bird, laptop, knife, 
# cellphone, paddle, truck, cow, power outlet, clock, drum, fork, bus, hanger, nightstand, pot/pan, sheep, guitar, 
# traffic cone, tea pot, keyboard, tripod, hockey stick, fan, dog, spoon, blackboard/whiteboard, balloon, 
# air conditioner, cymbal, mouse, telephone, pickup truck, orange, banana, airplane, luggage, skis, soccer, 
# trolley, oven, remote, combine with glove, paper towel, refrigerator, train, tomato, machinery vehicle, tent, 
# shampoo/shower gel, head phone, lantern, donut, cleaning products, sailboat, tangerine, pizza, kite, computer box, 
# elephant, toiletries, gas stove, broccoli, toilet, stroller, shovel, baseball bat, microwave, skateboard, surfboard,
# surveillance camera, gun, Life saver, cat, lemon, liquid soap, zebra, duck, sports car, giraffe, pumpkin, 
# Accordion/keyboard/piano, radiator, converter, tissue, carrot, washing machine, vent, cookies, cutting/chopping board, 
# tennis racket, candy, skating and skiing shoes, scissors, folder, baseball, strawberry, bow tie, pigeon, pepper, 
# coffee machine, bathtub, snowboard, suitcase, grapes, ladder, pear, american football, basketball, potato, paint brush, 
# printer, billiards, fire hydrant, goose, projector, sausage, fire extinguisher, extension cord, facial mask, tennis ball,
# chopsticks, Electronic stove and gas stove, pie, frisbee, kettle, hamburger, golf club, cucumber, clutch, blender, tong, 
# slide, hot dog, toothbrush, facial cleanser, mango, deer, egg, violin, marker, ship, chicken, onion, ice cream, 
# tape, wheelchair, plum, bar soap, scale, watermelon, cabbage, router/modem, golf ball, pine apple, crane, 
# fire truck, peach, cello, notepaper, tricycle, toaster, helicopter, green beans, brush, carriage, cigar, earphone, 
# penguin, hurdle, swing, radio, CD, parking meter, swan, garlic, french fries, horn, avocado, saxophone, trumpet, 
# sandwich, cue, kiwi fruit, bear, fishing rod, cherry, tablet, green vegetables, nuts, corn, key, screwdriver, globe,
# broom, pliers, hammer, volleyball, eggplant, trophy, board eraser, dates, rice, tape measure/ruler, dumbbell,
# hamimelon, stapler, camel, lettuce, goldfish, meat balls, medal, toothpaste, antelope, shrimp, rickshaw, trombone,
# pomegranate, coconut, jellyfish, mushroom, calculator, treadmill, butterfly, egg tart, cheese, pomelo, 
# pig, race car, rice cooker, tuba, crosswalk sign, papaya, hair dryer, green onion, chips, dolphin, sushi, 
# urinal, donkey, electric drill, spring rolls, tortoise/turtle, parrot, flute, measuring cup, shark, steak,
# poker card, binoculars, llama, radish, noodles, mop, yak, crab, microscope, barbell, Bread/bun, baozi, lion,
# red cabbage, polar bear, lighter, mangosteen, seal, comb, eraser, pitaya, scallop, pencil case, saw, 
# table tennis paddle, okra, starfish, monkey, eagle, durian, rabbit, game board, french horn, ambulance, 
# asparagus, hoverboard, pasta, target, hotair balloon, chainsaw, lobster, iron, flashlight" \
#--class_id custom \
#"chairs, tables, doors, couches, cabinets, shelves, desks, office chairs, beds, pillows, sinks, pictures, windows, toilets, bookshelves, monitors, curtains, books, armchairs, coffee tables, boxes, refrigerators, lamps, kitchen cabinets, towels, clothes, tvs, nightstands, counters, dressers, stools, cushions, plants, ceilings, bathtubs, end tables, dining tables, keyboards, bags, backpacks, toilet paper, printers, tv stands, whiteboards, blankets, shower curtains, trash cans, closets, stairs, microwaves, stoves, shoes, computer towers, bottles, bins, ottomans, benches, boards, washing machines, mirrors, copiers, baskets, sofa chairs, file cabinets, fans, laptops, showers"
#"human, sneakers, chair, hat, lamp, bottle, cabinet/shelf, cup, car, glasses, picture/frame, desk, handbag, street lights, book, plate, helmet, leather shoes, pillow, glove, potted plant, bracelet, flower, monitor, storage box, plants pot/vase, bench, wine glass, boots, dining table, umbrella, boat, flag, speaker, trash bin/can, stool, backpack, sofa, belt, carpet, basket, towel/napkin, slippers, bowl, barrel/bucket, coffee table, suv, toy, tie, bed, traffic light, pen/pencil, microphone, sandals, canned, necklace, mirror, faucet, bicycle, bread, high heels, ring, van, watch, combine with bowl, sink, horse, fish, apple, traffic sign, camera, candle, stuffed animal, cake, motorbike/motorcycle, wild bird, laptop, knife, cellphone, paddle, truck, cow, power outlet, clock, drum, fork, bus, hanger, nightstand, pot/pan, sheep, guitar, traffic cone, tea pot, keyboard, tripod, hockey stick, fan, dog, spoon, blackboard/whiteboard, balloon, air conditioner, cymbal, mouse, telephone, pickup truck, orange, banana, airplane, luggage, skis, soccer, trolley, oven, remote, combine with glove, paper towel, refrigerator, train, tomato, machinery vehicle, tent, shampoo/shower gel, head phone, lantern, donut, cleaning products, sailboat, tangerine, pizza, kite, computer box, elephant, toiletries, gas stove, broccoli, toilet, stroller, shovel, baseball bat, microwave, skateboard, surfboard, surveillance camera, gun, Life saver, cat, lemon, liquid soap, zebra, duck, sports car, giraffe, pumpkin, Accordion/keyboard/piano, radiator, converter, tissue, carrot, washing machine, vent, cookies, cutting/chopping board, tennis racket, candy, skating and skiing shoes, scissors, folder, baseball, strawberry, bow tie, pigeon, pepper, coffee machine, bathtub, snowboard, suitcase, grapes, ladder, pear, american football, basketball, potato, paint brush, printer, billiards, fire hydrant, goose, projector, sausage, fire extinguisher, extension cord, facial mask, tennis ball, chopsticks, Electronic stove and gas stove, pie, frisbee, kettle, hamburger, golf club, cucumber, clutch, blender, tong, slide, hot dog, toothbrush, facial cleanser, mango, deer, egg, violin, marker, ship, chicken, onion, ice cream, tape, wheelchair, plum, bar soap, scale, watermelon, cabbage, router/modem, golf ball, pine apple, crane, fire truck, peach, cello, notepaper, tricycle, toaster, helicopter, green beans, brush, carriage, cigar, earphone, penguin, hurdle, swing, radio, CD, parking meter, swan, garlic, french fries, horn, avocado, saxophone, trumpet, sandwich, cue, kiwi fruit, bear, fishing rod, cherry, tablet, green vegetables, nuts, corn, key, screwdriver, globe, broom, pliers, hammer, volleyball, eggplant, trophy, board eraser, dates, rice, tape measure/ruler, dumbbell, hamimelon, stapler, camel, lettuce, goldfish, meat balls, medal, toothpaste, antelope, shrimp, rickshaw, trombone, pomegranate, coconut, jellyfish, mushroom, calculator, treadmill, butterfly, egg tart, cheese, pomelo, pig, race car, rice cooker, tuba, crosswalk sign, papaya, hair dryer, green onion, chips, dolphin, sushi, urinal, donkey, electric drill, spring rolls, tortoise/turtle, parrot, flute, measuring cup, shark, steak, poker card, binoculars, llama, radish, noodles, mop, yak, crab, microscope, barbell, Bread/bun, baozi, lion, red cabbage, polar bear, lighter, mangosteen, seal, comb, eraser, pitaya, scallop, pencil case, saw, table tennis paddle, okra, starfish, monkey, eagle, durian, rabbit, game board, french horn, ambulance, asparagus, hoverboard, pasta, target, hotair balloon, chainsaw, lobster, iron, flashlight" \#
#cabinet, bed, chair, sofa, table, door, window, bookshelf, picture, counter, desk, curtain, refrigerator, showercurtrain, toilet, sink, bathtub, garbagebin, 
#"cabinet, bed, chair, sofa, table, door, window, bookshelf, picture, counter, desk, curtain, refrigerator, showercurtrain, toilet, sink, bathtub, garbagebin" \

#"toilet, bed ,chair, sofa, dresser ,table ,cabinet, bookshelf, pillow, sink ,bathtub, refridgerator, desk ,nightstand, counter, door, curtain ,box ,lamp ,bag
# type2class_semseg = {
#     "toilet": 0,
#     "bed": 1,
#     "chair": 2,
#     "sofa": 3,
#     "dresser": 4,
#     "table": 5,
#     "cabinet": 6,
#     "bookshelf": 7,
#     "pillow": 8,
#     "sink": 9,
#     "bathtub": 10,
#     "refridgerator": 11,
#     "desk": 12,
#     "night stand": 13,
#     "counter": 14,
#     "door":15,
#     "curtain": 16,
#     "box": 17,
#     "lamp": 18,
#     "bag": 19
# }